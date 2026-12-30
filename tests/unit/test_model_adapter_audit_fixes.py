# SPDX-License-Identifier: Apache-2.0
"""Regression tests for model adapter, contract, memory, and consumer audit fixes."""

from __future__ import annotations

import gc
import hashlib
import importlib
import json
import tracemalloc
import weakref
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from pynumbra.analysis.channels import reduce_bundle_target, run_channel_ablation
from pynumbra.analysis.comparison import compare_model_adapters
from pynumbra.analysis.interventions import run_occlusion_intervention
from pynumbra.core import SpatialGeometry, SpatialImage
from pynumbra.errors import (
    CapabilityError,
    ContractViolationError,
    InputError,
    UnsupportedInputError,
)
from pynumbra.models import (
    CallableModelAdapter,
    ModelCapability,
    ModelSpec,
    ModelTask,
    MonaiBundleAdapter,
    MonaiSlidingWindowAdapter,
    NNUNetV2Adapter,
    PredictionBundle,
    PyTorchModelAdapter,
    ScikitLearnModelAdapter,
    TargetSpec,
    load_monai_bundle_adapter,
    trace_executed_graph,
)
from pynumbra.models.pytorch import _summarize_tensor


def _spatial_image(
    arr: np.ndarray,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> SpatialImage:
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float64)
    shape = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    return SpatialImage(
        array=arr,
        geometry=SpatialGeometry(shape=shape, affine=affine, coordinate_system="LPS"),
        intensity_unit="HU",
    )


class _ConstProb4DPredictor:
    def __init__(self, probs: np.ndarray) -> None:
        self._probs = np.asarray(probs, dtype=np.float32)

    def predict_single_npy_array(
        self,
        input_image: Any,
        image_properties: Any,
        segmentation_previous_stage: Any = None,
        output_file_truncated: Any = None,
        save_or_return_probabilities: bool = False,
    ) -> Any:
        del image_properties, segmentation_previous_stage, output_file_truncated
        arr = np.asarray(input_image)
        labels = np.argmax(self._probs, axis=0).astype(np.int32)
        if save_or_return_probabilities:
            # Reflect input intensity in class 1 linearly so occlusion shift is analytical.
            p = self._probs.copy()
            mean_in = float(np.mean(arr))
            if mean_in == 0.0:
                p[1] = np.clip(p[1] * 0.5, 0.0, 1.0)
            return labels, p
        return labels


def test_aud03_4d_channel_axis_resolution_and_rejection() -> None:
    """AUD-03: 4D (C, D, H, W) probabilities resolve axis 0; ambiguous 4D is refused."""
    spatial = (4, 5, 6)
    img = _spatial_image(np.ones(spatial, dtype=np.float32))

    # Class 0 = 0.05, Class 1 = 0.75 (all-foreground), Class 2 = 0.20
    fg_probs = np.zeros((3, *spatial), dtype=np.float32)
    fg_probs[0] = 0.05
    fg_probs[1] = 0.75
    fg_probs[2] = 0.20

    # Class 0 = 0.90 (all-background), Class 1 = 0.05, Class 2 = 0.05
    bg_probs = np.zeros((3, *spatial), dtype=np.float32)
    bg_probs[0] = 0.90
    bg_probs[1] = 0.05
    bg_probs[2] = 0.05

    fg_adapter = NNUNetV2Adapter(
        _ConstProb4DPredictor(fg_probs), name="fg", return_probabilities=True
    )
    bg_adapter = NNUNetV2Adapter(
        _ConstProb4DPredictor(bg_probs), name="bg", return_probabilities=True
    )

    fg_bundle = fg_adapter.predict(img)
    assert fg_bundle.probabilities["probabilities"].shape == (3, 4, 5, 6)
    assert fg_bundle.output_axes["probabilities"] == ("channel", "slice", "row", "column")
    assert fg_bundle.to_summary_dict()["output_axes"] == {
        "probabilities": ["channel", "slice", "row", "column"]
    }

    target = TargetSpec(
        output_name="probabilities",
        source="probabilities",
        class_index=1,
        reduction="mean",
    )
    occ_mask = np.ones(spatial, dtype=bool)
    occ = run_occlusion_intervention(fg_adapter, img, target, occ_mask, fill_value=0.0)
    assert occ.metrics["baseline_target"] == pytest.approx(0.75, abs=1e-6)
    assert occ.metrics["occluded_target"] == pytest.approx(0.375, abs=1e-6)
    assert occ.metrics["target_delta"] == pytest.approx(-0.375, abs=1e-6)

    cmp = compare_model_adapters(fg_adapter, bg_adapter, img, target=target)
    assert cmp.prediction_dice == pytest.approx(0.0)
    assert cmp.target_scalar_a == pytest.approx(0.75, abs=1e-6)
    assert cmp.target_scalar_b == pytest.approx(0.05, abs=1e-6)

    # Ambiguous 4D without output_axes must fail loudly across all three consumers.
    ambig_bundle = PredictionBundle(
        model_name="ambig",
        task=ModelTask.SEGMENTATION,
        probabilities={"p": fg_probs},
    )
    with pytest.raises(ContractViolationError, match="Ambiguous 4D"):
        reduce_bundle_target(
            ambig_bundle,
            TargetSpec(output_name="p", source="probabilities", class_index=1),
        )

    ambig_adapter = CallableModelAdapter(
        lambda x: fg_probs,
        name="ambig_a",
        task=ModelTask.SEGMENTATION,
        output_name="p",
        output_kind="probabilities",
        input_axes=("channel", "slice", "row", "column"),
    )
    with pytest.raises(ContractViolationError, match="Ambiguous 4D"):
        run_occlusion_intervention(
            ambig_adapter,
            np.ones((1, *spatial), dtype=np.float32),
            TargetSpec(output_name="p", source="probabilities", class_index=1),
            occ_mask,
        )
    with pytest.raises(ContractViolationError, match="Ambiguous 4D"):
        compare_model_adapters(
            ambig_adapter, ambig_adapter, np.ones((1, *spatial), dtype=np.float32)
        )

    # Mismatched output_axes between two adapters is rejected.
    class _StubAxesAdapter:
        def __init__(self, axes: tuple[str, ...]) -> None:
            self._axes = axes
            self._spec = ModelSpec(
                name=f"stub_{axes[0]}",
                adapter="stub",
                framework="python",
                task=ModelTask.SEGMENTATION,
                input_axes=("slice", "row", "column"),
                output_names=("p",),
                capabilities=frozenset({ModelCapability.PREDICT, ModelCapability.PROBABILITIES}),
            )

        @property
        def spec(self) -> ModelSpec:
            return self._spec

        def capabilities(self) -> frozenset[ModelCapability]:
            return self._spec.capabilities

        def predict(self, image: Any, *, case_ref: Any = None) -> PredictionBundle:
            del image, case_ref
            return PredictionBundle(
                model_name=self._spec.name,
                task=ModelTask.SEGMENTATION,
                probabilities={"p": fg_probs},
                output_axes={"p": self._axes},
            )

        def inspect(self, *args: Any, **kwargs: Any) -> Any:
            raise CapabilityError("activations", "stub")

        def input_gradient(self, *args: Any, **kwargs: Any) -> Any:
            raise CapabilityError("gradients", "stub")

    with pytest.raises(ContractViolationError, match="channel axis mismatch"):
        compare_model_adapters(
            _StubAxesAdapter(("channel", "slice", "row", "column")),
            _StubAxesAdapter(("batch", "channel", "row", "column")),
            img,
        )

    # PredictionBundle.output_axes contract validation.
    with pytest.raises(ContractViolationError, match="sequence of axis names"):
        PredictionBundle(
            model_name="m",
            task=ModelTask.SEGMENTATION,
            probabilities={"p": fg_probs},
            output_axes={"p": "csrw"},  # type: ignore[dict-item]
        )
    with pytest.raises(ContractViolationError, match="ndim=4"):
        PredictionBundle(
            model_name="m",
            task=ModelTask.SEGMENTATION,
            probabilities={"p": fg_probs},
            output_axes={"p": ("slice", "row", "column")},
        )
    with pytest.raises(ContractViolationError, match="does not match any output"):
        PredictionBundle(
            model_name="m",
            task=ModelTask.SEGMENTATION,
            probabilities={"p": fg_probs},
            output_axes={"missing": ("channel", "slice", "row", "column")},
        )


def test_aud04_nnunet_multiclass_label_preservation() -> None:
    """AUD-04: Retain union mask and expose disjoint per-class boolean masks."""
    shape = (2, 3, 4)
    img = _spatial_image(np.zeros(shape, dtype=np.float32))
    labels = np.zeros(shape, dtype=np.int32)
    labels[0, 0, :] = 1
    labels[1, 1, :] = 2

    class _LabelStub:
        def __init__(self, out: np.ndarray) -> None:
            self._out = out

        def predict_single_npy_array(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            return self._out

    named = NNUNetV2Adapter(
        _LabelStub(labels),
        name="multi_named",
        class_names=("bg", "gtv", "oar"),
    )
    bundle = named.predict(img)
    assert set(bundle.masks) == {"mask", "gtv", "oar"}
    np.testing.assert_array_equal(bundle.masks["mask"], labels != 0)
    np.testing.assert_array_equal(bundle.masks["gtv"], labels == 1)
    np.testing.assert_array_equal(bundle.masks["oar"], labels == 2)
    assert not np.any(bundle.masks["gtv"] & bundle.masks["oar"])
    assert all(bundle.output_axes[k] == ("slice", "row", "column") for k in bundle.masks)

    # Without class_names, fall back to class_{c}.
    unnamed = NNUNetV2Adapter(_LabelStub(labels), name="multi_unnamed")
    ub = unnamed.predict(img)
    assert set(ub.masks) == {"mask", "class_1", "class_2"}
    np.testing.assert_array_equal(ub.masks["class_1"], labels == 1)
    np.testing.assert_array_equal(ub.masks["class_2"], labels == 2)

    # >2 declared class_names with only class 1 present still emits empty class mask.
    sparse = np.where(labels == 1, 1, 0).astype(np.int32)
    sb = NNUNetV2Adapter(
        _LabelStub(sparse), name="sparse", class_names=("bg", "gtv", "oar")
    ).predict(img)
    assert set(sb.masks) == {"mask", "gtv", "oar"}
    assert not np.any(sb.masks["oar"])

    # Class name colliding with output_name avoids clobbering union mask.
    colliding = NNUNetV2Adapter(
        _LabelStub(labels), name="collide", class_names=("bg", "mask", "oar")
    ).predict(img)
    assert set(colliding.masks) == {"mask", "class_1", "oar"}
    np.testing.assert_array_equal(colliding.masks["mask"], labels != 0)

    # CA-001: output_name="class_1" must never be overwritten by fallback f"class_{cls_idx}".
    out_collide = NNUNetV2Adapter(_LabelStub(labels), name="out_collide", output_name="class_1")
    ob = out_collide.predict(img)
    assert len(ob.masks) == 3
    np.testing.assert_array_equal(ob.masks["class_1"], labels != 0)
    cls1_keys = [k for k in ob.masks if k not in {"class_1", "class_2"}]
    assert len(cls1_keys) == 1
    np.testing.assert_array_equal(ob.masks[cls1_keys[0]], labels == 1)
    np.testing.assert_array_equal(ob.masks["class_2"], labels == 2)
    assert not np.any(ob.masks[cls1_keys[0]] & ob.masks["class_2"])

    # CA-001: class_names entry colliding with another class's fallback f"class_{m}"
    # must preserve both class masks and the union mask without silent overwrite.
    cross_collide = NNUNetV2Adapter(
        _LabelStub(labels), name="cross_collide", class_names=("bg", "class_2")
    )
    cb = cross_collide.predict(img)
    assert len(cb.masks) == 3
    np.testing.assert_array_equal(cb.masks["mask"], labels != 0)
    np.testing.assert_array_equal(cb.masks["class_2"], labels == 1)
    cls2_keys = [k for k in cb.masks if k not in {"mask", "class_2"}]
    assert len(cls2_keys) == 1
    np.testing.assert_array_equal(cb.masks[cls2_keys[0]], labels == 2)
    assert not np.any(cb.masks["class_2"] & cb.masks[cls2_keys[0]])

    # Negative labels are rejected loudly.
    neg_labels = labels.copy()
    neg_labels[0, 0, 0] = -1
    with pytest.raises(InputError, match="non-negative"):
        NNUNetV2Adapter(_LabelStub(neg_labels), name="neg").predict(img)


def test_aud05_channel_ablation_tuple_list_non_tensor_and_bool_indices() -> None:
    """AUD-05: Ablate tuple/list primary tensor, reject non-tensors and bool indices."""
    torch = pytest.importorskip("torch")
    nn = importlib.import_module("torch.nn")
    nn_base: type[Any] = nn.Module

    _BlockPair = namedtuple("_BlockPair", ["primary", "meta"])

    class _TupleLayer(nn_base):
        def __init__(self, out_kind: str) -> None:
            super().__init__()
            self.out_kind = out_kind

        def forward(self, x: Any) -> Any:
            if self.out_kind == "tuple":
                return (x, "aux_meta")
            if self.out_kind == "list":
                return [x, 42]
            if self.out_kind == "namedtuple":
                return _BlockPair(primary=x, meta="aux_nt")
            if self.out_kind == "no_primary_tensor":
                return ("not_a_tensor", x)
            return {"raw": x}

    class _WrapperNet(nn_base):
        def __init__(self, out_kind: str) -> None:
            super().__init__()
            self.conv = nn.Conv3d(1, 2, kernel_size=1, bias=False)
            with torch.no_grad():
                self.conv.weight.copy_(torch.tensor([[[[[1.0]]]], [[[[3.0]]]]]))
            self.block = _TupleLayer(out_kind)
            self.out_kind = out_kind

        def forward(self, x: Any) -> Any:
            h = self.conv(x)
            res = self.block(h)
            if self.out_kind in ("tuple", "list"):
                assert type(res) is (tuple if self.out_kind == "tuple" else list)
                return res[0].sum(dim=1, keepdim=True)
            if self.out_kind == "namedtuple":
                assert type(res) is _BlockPair
                assert res.meta == "aux_nt"
                return res.primary.sum(dim=1, keepdim=True)
            if self.out_kind == "no_primary_tensor":
                return res[1].sum(dim=1, keepdim=True)
            return res["raw"].sum(dim=1, keepdim=True)

    img = _spatial_image(np.ones((2, 2, 2), dtype=np.float32))
    target = TargetSpec(output_name="out", source="continuous_maps", reduction="mean")

    for kind in ("tuple", "list", "namedtuple"):
        adp = PyTorchModelAdapter(
            _WrapperNet(kind),
            name=f"net_{kind}",
            task=ModelTask.REGRESSION,
            output_name="out",
            output_kind="continuous_maps",
        )
        res = run_channel_ablation(adp, img, "block", target, channels=(1,), mode="zero")
        assert res.baseline_scalar == pytest.approx(4.0)
        assert res.entries[0].ablated_scalar == pytest.approx(1.0)
        assert res.entries[0].target_delta == pytest.approx(-3.0)

    for bad_kind in ("no_primary_tensor", "dict"):
        adp = PyTorchModelAdapter(
            _WrapperNet(bad_kind),
            name=f"net_{bad_kind}",
            task=ModelTask.REGRESSION,
            output_name="out",
            output_kind="continuous_maps",
        )
        with pytest.raises(InputError, match="not executed"):
            run_channel_ablation(adp, img, "block", target, channels=(0,))

    # Module returning a tensor during probe and non-primary-tensor during ablation hook
    # triggers UnsupportedInputError explicitly inside _ablate_hook.
    class _FlippingBlock(nn_base):
        def __init__(self, bad_out: str) -> None:
            super().__init__()
            self.calls = 0
            self.bad_out = bad_out

        def forward(self, x: Any) -> Any:
            self.calls += 1
            if self.calls == 1:
                return x
            if self.bad_out == "no_primary_tensor":
                return ("not_a_tensor", x)
            if self.bad_out == "empty_tuple":
                return ()
            return {"raw": x}

    class _FlippingNet(nn_base):
        def __init__(self, bad_out: str) -> None:
            super().__init__()
            self.conv = nn.Conv3d(1, 2, kernel_size=1, bias=False)
            self.block = _FlippingBlock(bad_out)

        def forward(self, x: Any) -> Any:
            h = self.conv(x)
            res = self.block(h)
            if isinstance(res, torch.Tensor):
                return res.sum(dim=1, keepdim=True)
            return h.sum(dim=1, keepdim=True)

    for bad_out in ("no_primary_tensor", "empty_tuple", "dict"):
        flip_adp = PyTorchModelAdapter(
            _FlippingNet(bad_out),
            name=f"flip_{bad_out}",
            task=ModelTask.REGRESSION,
            output_name="out",
            output_kind="continuous_maps",
        )
        with pytest.raises(UnsupportedInputError, match=r"primary torch\.Tensor"):
            run_channel_ablation(flip_adp, img, "block", target, channels=(0,))

    ok_adp = PyTorchModelAdapter(
        _WrapperNet("tuple"),
        name="bool_reject",
        task=ModelTask.REGRESSION,
        output_name="out",
        output_kind="continuous_maps",
    )
    with pytest.raises(InputError, match="bool"):
        run_channel_ablation(ok_adp, img, "block", target, channels=(True,))
    with pytest.raises(InputError, match="bool"):
        run_channel_ablation(ok_adp, img, "block", target, channels=((0, False),))


def test_aud06_occlusion_integer_dtype_promotion() -> None:
    """AUD-06: Promote int16/uint16 occluded inputs to float32; keep float64."""
    seen_dtypes: list[np.dtype[Any]] = []

    def _recording_mean(arr: np.ndarray) -> np.ndarray:
        seen_dtypes.append(arr.dtype)
        return arr.astype(np.float64)

    adp = CallableModelAdapter(
        _recording_mean,
        name="rec",
        task=ModelTask.REGRESSION,
        output_name="pred",
        output_kind="continuous_maps",
    )
    target = TargetSpec(output_name="pred", source="continuous_maps", reduction="mean")
    mask = np.zeros((2, 2, 2), dtype=bool)
    mask[0, 0, 0] = True

    # int16 with fractional fill must NOT truncate -1000.5 -> -1000
    ct_i16 = _spatial_image(np.full((2, 2, 2), 100, dtype=np.int16))
    # Use a raw adapter that preserves the incoming array dtype to verify fill precision.
    raw_seen: list[np.ndarray] = []

    class _RawPreservingAdapter:
        def __init__(self) -> None:
            self._spec = ModelSpec(
                name="raw_preserve",
                adapter="raw",
                framework="python",
                task=ModelTask.REGRESSION,
                input_axes=("slice", "row", "column"),
                output_names=("pred",),
                capabilities=frozenset({ModelCapability.PREDICT}),
            )

        @property
        def spec(self) -> ModelSpec:
            return self._spec

        def capabilities(self) -> frozenset[ModelCapability]:
            return self._spec.capabilities

        def predict(self, image: Any, *, case_ref: Any = None) -> PredictionBundle:
            del case_ref
            arr = np.asarray(image.array if isinstance(image, SpatialImage) else image)
            raw_seen.append(arr.copy())
            return PredictionBundle(
                model_name="raw_preserve",
                task=ModelTask.REGRESSION,
                continuous_maps={"pred": arr},
            )

        def inspect(self, *args: Any, **kwargs: Any) -> Any:
            raise CapabilityError("activations", "raw")

        def input_gradient(self, *args: Any, **kwargs: Any) -> Any:
            raise CapabilityError("gradients", "raw")

    raw_adp = _RawPreservingAdapter()
    res_i16 = run_occlusion_intervention(raw_adp, ct_i16, target, mask, fill_value=-1000.5)
    assert raw_seen[-1].dtype == np.float32
    assert float(raw_seen[-1][0, 0, 0]) == pytest.approx(-1000.5)
    assert res_i16.metrics["occluded_target"] == pytest.approx((7 * 100.0 - 1000.5) / 8.0)

    # uint16 with negative fill must NOT raise OverflowError
    ct_u16 = _spatial_image(np.full((2, 2, 2), 50, dtype=np.uint16))
    res_u16 = run_occlusion_intervention(raw_adp, ct_u16, target, mask, fill_value=-10.25)
    assert raw_seen[-1].dtype == np.float32
    assert float(raw_seen[-1][0, 0, 0]) == pytest.approx(-10.25)
    assert res_u16.metrics["occluded_target"] == pytest.approx((7 * 50.0 - 10.25) / 8.0)

    # float64 stays float64
    ct_f64 = _spatial_image(np.full((2, 2, 2), 1.0, dtype=np.float64))
    run_occlusion_intervention(raw_adp, ct_f64, target, mask, fill_value=0.123456789012345)
    assert raw_seen[-1].dtype == np.float64
    assert float(raw_seen[-1][0, 0, 0]) == pytest.approx(0.123456789012345, rel=0, abs=1e-14)
    assert adp.spec.name == "rec"


def test_aud07_and_aud39_monai_bundle_security_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-07 & AUD-39: Missing loader, empty state, device check, error class, metadata."""
    bundle = tmp_path / "bundle"
    (bundle / "configs").mkdir(parents=True)
    (bundle / "models").mkdir(parents=True)
    (bundle / "configs" / "inference.json").write_text(
        '{"network_def": {"type": "unet"}}', encoding="utf-8"
    )
    (bundle / "models" / "model.pt").write_bytes(b"weights")

    class _NoLoadStateDict:
        def __call__(self, x: Any) -> Any:
            return x

    class _HasLoadStateDict:
        def __init__(self) -> None:
            self.loaded: dict[str, Any] | None = None

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.loaded = dict(state)

        def __call__(self, x: Any) -> Any:
            return x

    def _make_import(net_factory: Any, torch_mod: Any) -> Any:
        real_import = importlib.import_module

        class _Parser:
            def __init__(self, *, config_files: list[str]) -> None:
                del config_files

            def get_parsed_content(self, key: str) -> Any:
                del key
                return net_factory()

        def _fake(name: str, package: str | None = None) -> Any:
            if name == "monai.bundle":
                return SimpleNamespace(ConfigParser=_Parser)
            if name == "torch":
                return torch_mod
            return real_import(name, package)

        return _fake

    class _MockTorch:
        def __init__(self, exc: Exception | None = None, payload: Any = None) -> None:
            self.exc = exc
            self.payload = {"w": [1.0]} if payload is None else payload
            self.bad_device = False

        def device(self, name: str) -> str:
            if self.bad_device:
                raise RuntimeError(f"bad device {name}")
            return name

        def load(self, path: Any, *, map_location: str, weights_only: bool) -> Any:
            del path, map_location, weights_only
            if self.exc is not None:
                raise self.exc
            return self.payload

    # Network lacking load_state_dict must raise InputError (never weights_loaded=True).
    monkeypatch.setattr(importlib, "import_module", _make_import(_NoLoadStateDict, _MockTorch()))
    with pytest.raises(InputError, match="load_state_dict"):
        load_monai_bundle_adapter(bundle, name="no_loader")

    # Invalid torch.device raises InputError before torch.load.
    bad_dev_torch = _MockTorch()
    bad_dev_torch.bad_device = True
    monkeypatch.setattr(importlib, "import_module", _make_import(_HasLoadStateDict, bad_dev_torch))
    with pytest.raises(InputError, match="Invalid torch device"):
        load_monai_bundle_adapter(bundle, name="bad_dev", device="cuda:99")

    # Empty state_dict mapping rejected with UnsupportedInputError.
    monkeypatch.setattr(
        importlib, "import_module", _make_import(_HasLoadStateDict, _MockTorch(payload={}))
    )
    with pytest.raises(UnsupportedInputError, match="empty state_dict"):
        load_monai_bundle_adapter(bundle, name="empty_state")

    # Non-pickle errors must NOT suggest allow_unsafe_pickle=True.
    for non_pickle_exc in (
        OSError("disk read failed"),
        RuntimeError("CUDA out of memory"),
        ValueError("corrupt tensor header"),
    ):
        monkeypatch.setattr(
            importlib,
            "import_module",
            _make_import(_HasLoadStateDict, _MockTorch(exc=non_pickle_exc)),
        )
        with pytest.raises(InputError) as excinfo:
            load_monai_bundle_adapter(bundle, name="non_pickle")
        assert "allow_unsafe_pickle" not in str(excinfo.value)

    # Caller metadata must NOT collide with loader metadata or overwrite provenance keys.
    monkeypatch.setattr(importlib, "import_module", _make_import(_HasLoadStateDict, _MockTorch()))
    loaded = load_monai_bundle_adapter(
        bundle,
        name="meta_safe",
        metadata={
            "custom": "kept",
            "weights_loaded": False,
            "network_class": "Spoofed",
            "checkpoint_sha256": "0" * 64,
        },
    )
    assert loaded.spec.metadata["custom"] == "kept"
    assert loaded.spec.metadata["weights_loaded"] is True
    assert loaded.spec.metadata["network_class"] == "_HasLoadStateDict"
    assert loaded.spec.metadata["checkpoint_sha256"] != "0" * 64

    # Reserved loader-owned kwargs raise ContractViolationError cleanly.
    with pytest.raises(ContractViolationError, match="loader-owned"):
        load_monai_bundle_adapter(bundle, name="collide", checkpoint_sha256="a" * 64)

    # MonaiBundleAdapter authoritative provenance protection.
    b_adp = MonaiBundleAdapter(
        _HasLoadStateDict(),
        name="b_auth",
        metadata={"network_class": "Spoofed", "device": "spoof", "extra": 1},
    )
    assert b_adp.spec.metadata["network_class"] == "_HasLoadStateDict"
    assert b_adp.spec.metadata["device"] == "cpu"
    assert b_adp.spec.metadata["extra"] == 1

    # MonaiSlidingWindowAdapter authoritative provenance protection.
    monkeypatch.undo()
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    sw_adp = MonaiSlidingWindowAdapter(
        torch.nn.Identity(),
        name="sw_auth",
        roi_size=(8, 8, 8),
        overlap=0.25,
        metadata={"roi_size": [1, 1, 1], "overlap": 0.99, "extra": 2},
    )
    assert sw_adp.spec.metadata["roi_size"] == [8, 8, 8]
    assert sw_adp.spec.metadata["overlap"] == 0.25
    assert sw_adp.spec.metadata["extra"] == 2


def test_aud08_nnunet_fold_tokens_and_config_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AUD-08: Reject traversal fold tokens, symlink config escapes, and hash configs."""
    stub = SimpleNamespace(predict_single_npy_array=lambda *a, **kw: None)
    for bad_fold in (
        "0/1",
        "0\\1",
        "..",
        "fold/..",
        ".",
        "0 1",
        " 0",
        "0\t",
        "0\x00",
        "0\x07",
        "0\x1b",
        "0\x7f",
    ):
        with pytest.raises(ContractViolationError):
            NNUNetV2Adapter(stub, name="m", folds=(bad_fold,))

    folder = tmp_path / "nnunet_model"
    (folder / "fold_0").mkdir(parents=True)
    (folder / "fold_0" / "checkpoint_final.pth").write_bytes(b"ckpt")
    plans_bytes = b'{"plans_name": "nnUNetPlans"}'
    dataset_bytes = b'{"labels": {"background": 0}}'
    fp_bytes = b'{"spacing": [1.0, 1.0, 1.0]}'
    (folder / "plans.json").write_bytes(plans_bytes)
    (folder / "dataset.json").write_bytes(dataset_bytes)
    (folder / "dataset_fingerprint.json").write_bytes(fp_bytes)

    class _FakePredictor:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs

        def initialize_from_trained_model_folder(self, **kwargs: Any) -> None:
            del kwargs

        def predict_single_npy_array(self, *args: Any, **kwargs: Any) -> Any:
            del args, kwargs
            return None

    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> Any:
        if name == "torch":
            return SimpleNamespace(device=lambda d: d)
        if name == "nnunetv2.inference.predict_from_raw_data":
            return SimpleNamespace(nnUNetPredictor=_FakePredictor)
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    adp = NNUNetV2Adapter.from_model_folder(folder, name="cfg_hash", allow_unsafe_pickle=True)
    assert adp.spec.metadata["config_sha256"] == {
        "plans.json": hashlib.sha256(plans_bytes).hexdigest(),
        "dataset.json": hashlib.sha256(dataset_bytes).hexdigest(),
        "dataset_fingerprint.json": hashlib.sha256(fp_bytes).hexdigest(),
    }

    # Symlink escape on plans.json must fail BEFORE importing nnunetv2.
    esc_folder = tmp_path / "esc_model"
    (esc_folder / "fold_0").mkdir(parents=True)
    (esc_folder / "fold_0" / "checkpoint_final.pth").write_bytes(b"ckpt")
    outside = tmp_path / "outside_plans.json"
    outside.write_bytes(b"{}")
    try:
        (esc_folder / "plans.json").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable on this platform")

    def _fail_import(name: str, package: str | None = None) -> Any:
        if "nnunetv2" in name:
            raise AssertionError("nnunetv2 must not be imported before config containment check")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fail_import)
    with pytest.raises(ContractViolationError, match="outside model_folder"):
        NNUNetV2Adapter.from_model_folder(esc_folder, name="esc", allow_unsafe_pickle=True)


def test_aud12_trace_executed_graph_does_not_pin_intermediates() -> None:
    """AUD-12: Intermediates are released immediately on both success and exception paths."""
    pytest.importorskip("torch")
    nn = importlib.import_module("torch.nn")
    nn_base: type[Any] = nn.Module

    refs: list[weakref.ReferenceType[Any]] = []
    mid_alive: list[bool] = []

    class _ChainNet(nn_base):
        def __init__(self, *, fail: bool = False) -> None:
            super().__init__()
            self.fail = fail
            self.a = nn.Conv3d(1, 2, kernel_size=1)
            self.b = nn.Conv3d(2, 2, kernel_size=1)
            self.c = nn.Conv3d(2, 1, kernel_size=1)

        def forward(self, x: Any) -> Any:
            h1 = self.a(x)
            refs.append(weakref.ref(h1))
            h2 = self.b(h1)
            del h1
            gc.collect()
            mid_alive.append(refs[-1]() is not None)
            if self.fail:
                raise RuntimeError("boom")
            return self.c(h2)

    img = _spatial_image(np.ones((4, 4, 4), dtype=np.float32))
    ok_adp = PyTorchModelAdapter(_ChainNet(fail=False), name="ok_chain", task=ModelTask.REGRESSION)
    graph = trace_executed_graph(ok_adp, img, attempt_fx=True)
    gc.collect()
    assert refs
    assert mid_alive
    assert all(alive is False for alive in mid_alive)
    assert refs[-1]() is None
    assert any(e.target == "output" for e in graph.edges)

    refs.clear()
    mid_alive.clear()
    fail_adp = PyTorchModelAdapter(
        _ChainNet(fail=True), name="fail_chain", task=ModelTask.REGRESSION
    )
    with pytest.raises(RuntimeError, match="boom"):
        trace_executed_graph(fail_adp, img, attempt_fx=False)
    gc.collect()
    assert refs
    assert mid_alive
    assert all(alive is False for alive in mid_alive)
    assert refs[-1]() is None


def test_aud13_summarize_tensor_bounded_memory_and_accuracy() -> None:
    """AUD-13: Chunked stats match float64 reference with peak overhead < 1.5x tensor size."""
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(42)
    arr = rng.normal(loc=1.5, scale=2.0, size=(1, 16, 64, 64, 64)).astype(np.float32)
    arr[0, 0, 0, 0, 0] = 0.0
    arr[0, 1, 2, 3, 4] = np.nan
    arr[0, 2, 3, 4, 5] = np.inf
    tensor = torch.from_numpy(arr)
    tensor_nbytes = int(tensor.numel() * tensor.element_size())

    tracemalloc.start()
    try:
        summary = _summarize_tensor("big", 0, tensor, retain_array=False, torch=torch)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert summary.array is None
    assert summary.nbytes == tensor_nbytes
    assert peak < 1.5 * tensor_nbytes, f"Peak overhead {peak} >= 1.5x {tensor_nbytes}"

    arr64 = arr.astype(np.float64)
    finite = arr64[np.isfinite(arr64)]
    assert summary.nonfinite_count == 2
    assert summary.mean == pytest.approx(float(np.mean(finite)), rel=1e-6)
    assert summary.std == pytest.approx(float(np.std(finite)), rel=1e-6)
    assert summary.min == pytest.approx(float(np.min(finite)), rel=1e-6)
    assert summary.max == pytest.approx(float(np.max(finite)), rel=1e-6)
    assert summary.l2_norm == pytest.approx(float(np.linalg.norm(finite)), rel=1e-6)
    assert summary.zero_fraction == pytest.approx(
        float(np.count_nonzero(finite == 0.0) / finite.size), rel=1e-9
    )
    assert summary.channel_means is not None
    assert len(summary.channel_means) == 16
    for ch_idx in range(16):
        ch_slice = arr64[:, ch_idx]
        ch_fin = ch_slice[np.isfinite(ch_slice)]
        assert summary.channel_means[ch_idx] == pytest.approx(float(np.mean(ch_fin)), rel=1e-6)


def test_aud29_30_31_32_33_34_pytorch_monai_sklearn_contracts() -> None:
    """AUD-29, 30, 31, 32, 33, 34: bf16, fp64, mixed train state, guards, geometry, sklearn."""
    torch = pytest.importorskip("torch")
    nn = importlib.import_module("torch.nn")
    pytest.importorskip("monai")
    nn_base: type[Any] = nn.Module

    # AUD-29: bfloat16 output converted cleanly; ActivationSummary preserves dtype == 'bfloat16'.
    class _Bf16Net(nn_base):
        def __init__(self) -> None:
            super().__init__()
            self.act = nn.Identity()

        def forward(self, x: Any) -> Any:
            return self.act(x.to(torch.bfloat16))

    img = _spatial_image(np.full((2, 3, 4), 0.5, dtype=np.float32))
    bf16_adp = PyTorchModelAdapter(
        _Bf16Net(),
        name="bf16",
        task=ModelTask.SEGMENTATION,
        output_name="out",
        apply_sigmoid=True,
    )
    bf16_bundle = bf16_adp.predict(img)
    assert bf16_bundle.logits["out"].dtype == np.float32
    assert bf16_bundle.probabilities["out"].dtype == np.float32
    bf16_insp = bf16_adp.inspect(img, ["act"])
    assert bf16_insp.activations[0].dtype == "bfloat16"
    assert bf16_insp.activations[0].nbytes == 2 * 3 * 4 * 2

    # Also verify bfloat16/float16 softmax upcast path.
    class _LowPrecSoftmaxNet(nn_base):
        def __init__(self, dt: Any) -> None:
            super().__init__()
            self._dt = dt

        def forward(self, x: Any) -> Any:
            return torch.cat([x, -x], dim=1).to(self._dt)

    for dt in (torch.bfloat16, torch.float16):
        sm_adp = PyTorchModelAdapter(
            _LowPrecSoftmaxNet(dt),
            name="lp_sm",
            task=ModelTask.SEGMENTATION,
            output_name="out",
            apply_softmax=True,
        )
        sm_probs = sm_adp.predict(img).probabilities["out"]
        assert sm_probs.dtype == np.float32
        np.testing.assert_allclose(np.sum(sm_probs, axis=1), 1.0, atol=1e-5)

    # AUD-30: float64 input is NOT truncated through float32.
    class _Identity64(nn_base):
        def forward(self, x: Any) -> Any:
            return x

    base_val = np.float64(1.0)
    delta_f64 = np.float64(1e-9)
    arr64 = np.full((2, 2, 2), base_val, dtype=np.float64)
    arr64[0, 0, 0] = base_val + delta_f64
    fp64_adp = PyTorchModelAdapter(
        _Identity64(),
        name="fp64",
        task=ModelTask.REGRESSION,
        output_name="out",
        output_kind="continuous_maps",
        dtype="float64",
    )
    fp64_out = fp64_adp.predict(arr64[np.newaxis, np.newaxis, ...]).continuous_maps["out"]
    assert fp64_out.dtype == np.float64
    assert float(fp64_out[0, 0, 0, 0, 0] - fp64_out[0, 0, 1, 1, 1]) == pytest.approx(1e-9, rel=1e-4)

    # AUD-31: Mixed per-submodule .training state restored verbatim.
    class _MixedModeNet(nn_base):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv3d(1, 1, kernel_size=1)
            self.bn = nn.BatchNorm3d(1)
            self.drop = nn.Dropout3d(p=0.1)
            self.train()
            self.bn.eval()

        def forward(self, x: Any) -> Any:
            return self.drop(self.bn(self.conv(x)))

    mixed = _MixedModeNet()
    mixed_adp = PyTorchModelAdapter(mixed, name="mixed", task=ModelTask.REGRESSION)
    mixed_adp.predict(img)
    assert mixed.training is True
    assert mixed.conv.training is True
    assert mixed.bn.training is False
    assert mixed.drop.training is True
    mixed_adp.inspect(img, ["conv"])
    assert mixed.bn.training is False
    assert mixed.drop.training is True
    mixed_adp.input_gradient(
        img, TargetSpec(output_name="output", source="logits", class_index=0, reduction="sum")
    )
    assert mixed.bn.training is False
    assert mixed.drop.training is True

    sw_mixed = MonaiSlidingWindowAdapter(mixed, name="sw_mixed", roi_size=(2, 2, 2))
    sw_mixed.predict(img)
    assert mixed.bn.training is False
    assert mixed.drop.training is True

    bundle_mixed = MonaiBundleAdapter(mixed, name="bundle_mixed")
    bundle_mixed.predict(img)
    assert mixed.bn.training is False
    assert mixed.drop.training is True

    # AUD-32: MonaiSlidingWindowAdapter rejects apply_softmax/sigmoid with output_kind != 'logits'.
    with pytest.raises(ContractViolationError, match="output_kind == 'logits'"):
        MonaiSlidingWindowAdapter(
            mixed,
            name="bad_sm",
            roi_size=(2, 2, 2),
            output_kind="probabilities",
            apply_softmax=True,
        )
    with pytest.raises(ContractViolationError, match="output_kind == 'logits'"):
        MonaiSlidingWindowAdapter(
            mixed,
            name="bad_sig",
            roi_size=(2, 2, 2),
            output_kind="continuous_maps",
            apply_sigmoid=True,
        )

    # AUD-33: Enum parsing wrapped in ContractViolationError, up-front capability checks,
    # and non-differentiable scalar guard.
    with pytest.raises(ContractViolationError, match="ModelTask"):
        ModelSpec(
            name="bad_task",
            adapter="callable",
            framework="python",
            task="not_a_task",  # type: ignore[arg-type]
            input_axes=("slice",),
            output_names=("out",),
            capabilities=frozenset({ModelCapability.PREDICT}),
        )
    with pytest.raises(ContractViolationError, match="ModelCapability"):
        ModelSpec(
            name="bad_cap",
            adapter="callable",
            framework="python",
            task=ModelTask.SEGMENTATION,
            input_axes=("slice",),
            output_names=("out",),
            capabilities=frozenset({ModelCapability.PREDICT, "bogus"}),  # type: ignore[arg-type]
        )
    ok_spec = ModelSpec(
        name="ok",
        adapter="callable",
        framework="python",
        task=ModelTask.SEGMENTATION,
        input_axes=("slice",),
        output_names=("out",),
        capabilities=frozenset({ModelCapability.PREDICT}),
    )
    with pytest.raises(ContractViolationError, match="ModelCapability"):
        ok_spec.supports("bogus")
    with pytest.raises(ContractViolationError, match="ModelCapability"):
        ok_spec.require("bogus")

    # Up-front capability error before forward inference in run_channel_ablation & compare.
    class _CountingNet(nn_base):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0
            self.conv = nn.Conv3d(1, 1, kernel_size=1)

        def forward(self, x: Any) -> Any:
            self.calls += 1
            return self.conv(x)

    cnt_net = _CountingNet()
    cnt_adp = PyTorchModelAdapter(cnt_net, name="cnt", task=ModelTask.REGRESSION)
    with pytest.raises(CapabilityError, match="probabilities"):
        run_channel_ablation(
            cnt_adp,
            img,
            "conv",
            TargetSpec(output_name="output", source="probabilities"),
        )
    assert cnt_net.calls == 0

    no_act = CallableModelAdapter(
        lambda x: (_ for _ in ()).throw(AssertionError("predict must not run")),
        name="no_act",
        task=ModelTask.REGRESSION,
    )
    with pytest.raises(CapabilityError, match="CKA") as exc_act:
        compare_model_adapters(no_act, no_act, img, layers=("conv",))
    assert exc_act.value.capability == "activations"
    with pytest.raises(CapabilityError, match="probabilities"):
        compare_model_adapters(
            no_act,
            no_act,
            img,
            target=TargetSpec(output_name="output", source="probabilities"),
        )

    # Non-differentiable scalar raises ContractViolationError in input_gradient.
    class _DetachedNet(nn_base):
        def forward(self, x: Any) -> Any:
            return x.detach() * 0.0

    det_adp = PyTorchModelAdapter(_DetachedNet(), name="det", task=ModelTask.REGRESSION)
    with pytest.raises(ContractViolationError, match="not differentiable"):
        det_adp.input_gradient(
            img,
            TargetSpec(output_name="output", source="logits", class_index=0, reduction="sum"),
        )

    # AUD-34: Geometry attached only when trailing 3D spatial shape matches image.geometry.shape.
    cls_callable = CallableModelAdapter(
        lambda x: np.array([0.2, 0.8], dtype=np.float32),
        name="cls_call",
        task=ModelTask.CLASSIFICATION,
        output_kind="probabilities",
    )
    assert cls_callable.predict(img).geometry is None

    class _DownsampleNet(nn_base):
        def forward(self, x: Any) -> Any:
            return x[:, :, ::2, :, :]

    ds_adp = PyTorchModelAdapter(_DownsampleNet(), name="ds", task=ModelTask.SEGMENTATION)
    assert ds_adp.predict(img).geometry is None
    ds_bundle = MonaiBundleAdapter(_DownsampleNet(), name="ds_bundle")
    assert ds_bundle.predict(img).geometry is None

    # AUD-34: ScikitLearnModelAdapter rejects conflicting feature_names vs feature_names_in_.
    pytest.importorskip("sklearn")
    sk_linear = importlib.import_module("sklearn.linear_model")

    class _NamedEstimator(sk_linear.Ridge):  # type: ignore[misc]
        pass

    est = _NamedEstimator()
    est.fit(np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]), np.array([1.0, 2.0, 3.0]))
    est.feature_names_in_ = np.array(["f_a", "f_b"], dtype=object)
    with pytest.raises(
        ContractViolationError, match=r"conflicts with estimator\.feature_names_in_"
    ):
        ScikitLearnModelAdapter(
            est,
            name="conflict_sk",
            task=ModelTask.REGRESSION,
            feature_names=("f_b", "f_a"),
        )
    # Matching order succeeds.
    ok_sk = ScikitLearnModelAdapter(
        est,
        name="ok_sk",
        task=ModelTask.REGRESSION,
        feature_names=("f_a", "f_b"),
    )
    assert ok_sk.spec.metadata["expected_feature_names"] == ["f_a", "f_b"]
    # Unused json import check
    assert json.dumps(ok_sk.spec.to_dict())
