# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar, Literal

import numpy as np
import pytest

from pynumbra.artifacts.hashing import aggregate_sha256
from pynumbra.core import SpatialGeometry, SpatialImage
from pynumbra.errors import (
    CapabilityError,
    ContractViolationError,
    GeometryError,
    InputError,
    UnsupportedInputError,
)
from pynumbra.models import (
    MonaiBundleAdapter,
    MonaiModelAdapter,
    NNUNetV2Adapter,
    load_monai_bundle_adapter,
)
from pynumbra.models.contracts import ModelCapability, ModelTask


def _geom(
    shape: tuple[int, int, int],
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    coordinate_system: Literal["LPS", "RAS"] = "LPS",
) -> SpatialGeometry:
    affine = np.eye(4)
    affine[0, 0], affine[1, 1], affine[2, 2] = spacing
    affine[:3, 3] = origin
    return SpatialGeometry(shape=shape, affine=affine, coordinate_system=coordinate_system)


def _image(
    arr: np.ndarray,
    *,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    coordinate_system: Literal["LPS", "RAS"] = "LPS",
) -> SpatialImage:
    shape = (int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2]))
    return SpatialImage(
        array=np.asarray(arr, dtype=np.float32),
        geometry=_geom(
            shape,
            spacing=spacing,
            origin=origin,
            coordinate_system=coordinate_system,
        ),
        intensity_unit="HU",
    )


class StubPredictor:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict_single_npy_array(
        self,
        input_image: Any,
        image_properties: Any,
        segmentation_previous_stage: Any = None,
        output_file_truncated: Any = None,
        save_or_return_probabilities: bool = False,
    ) -> Any:
        arr = np.array(input_image, copy=True)
        self.calls.append(
            {
                "input_image": arr,
                "image_properties": dict(image_properties),
                "segmentation_previous_stage": segmentation_previous_stage,
                "output_file_truncated": output_file_truncated,
                "save_or_return_probabilities": save_or_return_probabilities,
            }
        )
        labels = (arr[0] > 0.5).astype(np.int32) * 2
        if save_or_return_probabilities:
            p1 = np.clip(arr[0].astype(np.float32), 0.0, 1.0)
            probs = np.stack([1.0 - p1, p1], axis=0)
            return labels, probs
        return labels


class _FixedStub:
    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    def predict_single_npy_array(
        self,
        input_image: Any,
        image_properties: Any,
        segmentation_previous_stage: Any = None,
        output_file_truncated: Any = None,
        save_or_return_probabilities: bool = False,
    ) -> Any:
        self.calls.append(
            {
                "input_shape": tuple(int(dim) for dim in np.asarray(input_image).shape),
                "save": save_or_return_probabilities,
            }
        )
        return self.result


def test_nnunet_single_image_prediction_and_provenance() -> None:
    stub = StubPredictor()
    adapter = NNUNetV2Adapter(stub, name="seg_model", metadata={"site": "lab_a"})
    shape = (4, 5, 6)
    geom = _geom(shape, spacing=(3.0, 1.5, 0.75), origin=(1.0, 2.0, 3.0))
    arr = np.linspace(0.0, 1.0, 120, dtype=np.float32).reshape(shape)
    image = SpatialImage(array=arr, geometry=geom, intensity_unit="HU")

    bundle = adapter.predict(image)
    assert len(stub.calls) == 1
    call = stub.calls[0]
    assert call["input_image"].shape == (1, 4, 5, 6)
    assert call["input_image"].dtype == np.float32
    np.testing.assert_allclose(call["input_image"][0], arr)
    assert call["image_properties"] == {"spacing": (3.0, 1.5, 0.75)}
    assert call["segmentation_previous_stage"] is None
    assert call["output_file_truncated"] is None
    assert call["save_or_return_probabilities"] is False

    direct = stub.predict_single_npy_array(
        arr[np.newaxis, ...],
        {"spacing": (3.0, 1.5, 0.75)},
        segmentation_previous_stage=None,
        output_file_truncated=None,
        save_or_return_probabilities=False,
    )
    expected_mask = np.asarray(direct != 0, dtype=np.bool_)
    assert bundle.masks["mask"].dtype == np.bool_
    np.testing.assert_array_equal(bundle.masks["mask"], expected_mask)
    assert bool(np.any(bundle.masks["mask"]))
    assert bundle.probabilities == {}
    assert bundle.logits == {}
    assert bundle.geometry == geom
    assert bundle.model_name == "seg_model"
    assert bundle.task == ModelTask.SEGMENTATION
    assert len(bundle.lineage) == 1
    step = bundle.lineage[0]
    assert step.name == "model.nnunet_v2"
    params = step.parameters
    assert params["model_name"] == "seg_model"
    assert params["adapter"] == "nnunet_v2"
    assert params["input_mode"] == "single_image"
    assert params["n_channels"] == 1
    assert params["spacing_mm"] == [3.0, 1.5, 0.75]
    assert params["tile_step_size"] == 0.5
    assert params["use_gaussian"] is True
    assert params["use_mirroring"] is True
    assert params["folds"] == [0]
    assert params["return_probabilities"] is False
    assert params["checkpoint_sha256"] is None
    assert params["predictor_class"] == "StubPredictor"

    spec = adapter.spec
    assert spec.adapter == "nnunet_v2"
    assert spec.framework == "nnunetv2"
    assert spec.input_axes == ("channel", "slice", "row", "column")
    assert spec.output_names == ("mask",)
    assert spec.metadata["site"] == "lab_a"
    assert spec.metadata["spacing_mm"] is None
    assert spec.metadata["tile_step_size"] == 0.5
    assert spec.metadata["use_gaussian"] is True
    assert spec.metadata["use_mirroring"] is True
    assert spec.metadata["folds"] == [0]
    assert spec.metadata["return_probabilities"] is False
    assert spec.metadata["output_name"] == "mask"
    caps = adapter.capabilities()
    assert ModelCapability.PREDICT in caps
    assert ModelCapability.GRADIENTS not in caps
    assert ModelCapability.ACTIVATIONS not in caps
    json.dumps(bundle.to_dict(), allow_nan=False)
    json.dumps(spec.to_dict(), allow_nan=False)

    with pytest.raises(CapabilityError):
        adapter.inspect(image, ["layer"])
    with pytest.raises(CapabilityError):
        adapter.input_gradient(image, object())  # type: ignore[arg-type]


def test_nnunet_multichannel_sequence_and_mapping_inputs() -> None:
    stub = StubPredictor()
    adapter = NNUNetV2Adapter(stub, name="multi")
    shape = (3, 4, 4)
    spacing = (2.0, 1.0, 0.5)
    arr1 = np.zeros(shape, dtype=np.float32)
    arr1[0, 0, 0] = 0.9
    arr2 = np.full(shape, 0.2, dtype=np.float32)
    img1 = _image(arr1, spacing=spacing)
    img2 = _image(arr2, spacing=spacing)

    seq_bundle = adapter.predict([img1, img1])
    seq_call = stub.calls[-1]
    assert seq_call["input_image"].shape == (2, 3, 4, 4)
    np.testing.assert_allclose(seq_call["input_image"][0], arr1)
    assert seq_bundle.lineage[-1].parameters["input_mode"] == "sequence"
    assert seq_bundle.lineage[-1].parameters["n_channels"] == 2
    assert seq_bundle.masks["mask"][0, 0, 0]

    map_bundle = adapter.predict({"a": img1, "b": img2})
    map_call = stub.calls[-1]
    assert map_call["input_image"].shape == (2, 3, 4, 4)
    np.testing.assert_allclose(map_call["input_image"][1], arr2)
    assert map_bundle.lineage[-1].parameters["input_mode"] == "mapping"
    expected = (arr1 > 0.5).astype(np.bool_)
    np.testing.assert_array_equal(map_bundle.masks["mask"], expected)

    with pytest.raises(InputError):
        adapter.predict([])
    with pytest.raises(InputError):
        adapter.predict({})
    with pytest.raises(ContractViolationError):
        adapter.predict(["not an image"])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError):
        adapter.predict({"": img1})
    with pytest.raises(ContractViolationError):
        adapter.predict({"a": "bad"})  # type: ignore[dict-item]
    wrong_shape = _image(np.zeros((3, 4, 5), dtype=np.float32), spacing=spacing)
    with pytest.raises(GeometryError):
        adapter.predict([img1, wrong_shape])
    shifted = _image(arr2, spacing=spacing, origin=(0.01, 0.0, 0.0))
    with pytest.raises(GeometryError):
        adapter.predict([img1, shifted])
    ras = _image(arr2, spacing=spacing, coordinate_system="RAS")
    with pytest.raises(GeometryError):
        adapter.predict({"a": img1, "b": ras})


def test_nnunet_raw_array_input_and_spacing_validation() -> None:
    stub = StubPredictor()
    arr = np.zeros((2, 3, 4, 4), dtype=np.float32)
    arr[0, 0, 0, 0] = 0.8
    no_spacing = NNUNetV2Adapter(stub, name="raw")
    with pytest.raises(InputError):
        no_spacing.predict(arr)
    with_spacing = NNUNetV2Adapter(stub, name="raw", spacing=(2.0, 1.0, 0.5))
    bundle = with_spacing.predict(arr)
    call = stub.calls[-1]
    assert call["image_properties"] == {"spacing": (2.0, 1.0, 0.5)}
    assert call["input_image"].shape == (2, 3, 4, 4)
    assert bundle.geometry is None
    assert bundle.lineage[-1].parameters["input_mode"] == "array"
    assert bundle.lineage[-1].parameters["n_channels"] == 2
    assert with_spacing.spec.metadata["spacing_mm"] == [2.0, 1.0, 0.5]
    assert bundle.masks["mask"][0, 0, 0]

    with_spacing.predict(arr.astype(np.int16))
    assert stub.calls[-1]["input_image"].dtype == np.float32
    with pytest.raises(InputError):
        with_spacing.predict(np.zeros((3, 4, 4), dtype=np.float32))
    with pytest.raises(InputError):
        with_spacing.predict(np.array([["x"]], dtype=object))
    with pytest.raises(InputError):
        with_spacing.predict(np.zeros((1, 2, 3, 4), dtype=np.bool_))


def test_nnunet_return_probabilities_and_output_validation() -> None:
    shape = (3, 4, 4)
    geom = _geom(shape)
    arr = np.linspace(0.0, 1.0, 48, dtype=np.float32).reshape(shape)
    img = SpatialImage(array=arr, geometry=geom, intensity_unit="HU")
    stub = StubPredictor()
    probs_adapter = NNUNetV2Adapter(stub, name="probs", return_probabilities=True)
    assert ModelCapability.PROBABILITIES in probs_adapter.capabilities()
    bundle = probs_adapter.predict(img)
    call = stub.calls[-1]
    assert call["save_or_return_probabilities"] is True
    assert call["input_image"].shape == (1, 3, 4, 4)
    assert bundle.probabilities.keys() == {"probabilities"}
    assert bundle.masks == {}
    probs = bundle.probabilities["probabilities"]
    assert probs.shape == (2, 3, 4, 4)
    assert float(probs.min()) >= 0.0
    assert float(probs.max()) <= 1.0
    np.testing.assert_allclose(probs[0] + probs[1], 1.0, atol=1e-6)
    assert probs_adapter.spec.output_names == ("probabilities",)
    assert bundle.lineage[-1].parameters["return_probabilities"] is True
    json.dumps(bundle.to_dict(), allow_nan=False)

    custom = NNUNetV2Adapter(
        StubPredictor(), name="probs_custom", return_probabilities=True, output_name="probs_out"
    )
    assert custom.spec.output_names == ("probs_out",)
    assert custom.predict(img).probabilities.keys() == {"probs_out"}
    masked = NNUNetV2Adapter(StubPredictor(), name="masked", output_name="roi_mask")
    masked_bundle = masked.predict(img)
    assert masked_bundle.masks.keys() == {"roi_mask", "class_2"}
    np.testing.assert_array_equal(masked_bundle.masks["roi_mask"], masked_bundle.masks["class_2"])

    with pytest.raises(InputError):
        NNUNetV2Adapter(
            _FixedStub(np.zeros(shape, dtype=np.int32)), name="bad", return_probabilities=True
        ).predict(img)
    with pytest.raises(InputError):
        NNUNetV2Adapter(
            _FixedStub((np.zeros(shape, dtype=np.int32),)),
            name="bad",
            return_probabilities=True,
        ).predict(img)
    with pytest.raises(InputError):
        NNUNetV2Adapter(
            _FixedStub((np.zeros(shape, dtype=np.int32), np.zeros((2, 3, 4), dtype=np.float32))),
            name="bad",
            return_probabilities=True,
        ).predict(img)
    bad_dtype_probs = np.full((2, 3, 4, 4), "x", dtype=object)
    with pytest.raises(InputError):
        NNUNetV2Adapter(
            _FixedStub((np.zeros(shape, dtype=np.int32), bad_dtype_probs)),
            name="bad",
            return_probabilities=True,
        ).predict(img)
    three_d_probs = np.zeros(shape, dtype=np.float32)
    three_d = NNUNetV2Adapter(
        _FixedStub((np.zeros(shape, dtype=np.int32), three_d_probs)),
        name="three_d",
        return_probabilities=True,
    ).predict(img)
    np.testing.assert_array_equal(three_d.probabilities["probabilities"], three_d_probs)
    too_large = np.full((2, 3, 4, 4), 2.0, dtype=np.float32)
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(
            _FixedStub((np.zeros(shape, dtype=np.int32), too_large)),
            name="bad",
            return_probabilities=True,
        ).predict(img)

    with pytest.raises(InputError):
        NNUNetV2Adapter(_FixedStub(np.zeros(shape, dtype=np.float32)), name="bad").predict(img)
    with pytest.raises(InputError):
        NNUNetV2Adapter(_FixedStub(np.zeros((3, 4, 5), dtype=np.int32)), name="bad").predict(img)
    with pytest.raises(InputError):
        NNUNetV2Adapter(_FixedStub(np.zeros((2, 3, 4, 4), dtype=np.int32)), name="bad").predict(img)
    labeled = (np.arange(48).reshape(shape) % 2).astype(np.int32)
    bundle4 = NNUNetV2Adapter(_FixedStub(labeled[np.newaxis, ...]), name="ok").predict(img)
    np.testing.assert_array_equal(bundle4.masks["mask"], labeled != 0)
    bool_bundle = NNUNetV2Adapter(_FixedStub(labeled != 0), name="ok").predict(img)
    np.testing.assert_array_equal(bool_bundle.masks["mask"], labeled != 0)


def test_nnunet_constructor_validation() -> None:
    stub = StubPredictor()
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(object(), name="m")
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(SimpleNamespace(), name="m")
    for bad_name in ("", "   ", 1):
        with pytest.raises(ContractViolationError):
            NNUNetV2Adapter(stub, name=bad_name)  # type: ignore[arg-type]
    bad_spacings: list[Any] = [
        (1.0, 2.0),
        (1.0, 2.0, 3.0, 4.0),
        (0.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, float("nan"), 1.0),
        (1.0, float("inf"), 1.0),
        (True, 1.0, 1.0),
        (1.0, "1", 1.0),
        "abc",
        5.0,
    ]
    for spacing in bad_spacings:
        with pytest.raises(ContractViolationError):
            NNUNetV2Adapter(stub, name="m", spacing=spacing)
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(stub, name="m", return_probabilities=1)  # type: ignore[arg-type]
    for bad_tile in (0.0, 1.5, -0.5, float("nan"), float("inf"), True, "0.5"):
        with pytest.raises(ContractViolationError):
            NNUNetV2Adapter(stub, name="m", tile_step_size=bad_tile)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(stub, name="m", use_gaussian=1)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(stub, name="m", use_mirroring=0)  # type: ignore[arg-type]
    for bad_folds in ((), (True,), (-1,), ("",), (1.5,), (["x"],)):
        with pytest.raises(ContractViolationError):
            NNUNetV2Adapter(stub, name="m", folds=bad_folds)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(stub, name="m", folds=5)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(stub, name="m", output_name="")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter(stub, name="m", metadata=["x"])  # type: ignore[arg-type]
    ok = NNUNetV2Adapter(
        stub,
        name="m",
        spacing=(1.0, 2.0, 3.0),
        tile_step_size=1.0,
        folds=("all", 2),
        class_names=("background", "roi"),
    )
    assert ok.spec.metadata["folds"] == ["all", 2]
    assert ok.spec.class_names == ("background", "roi")
    assert ok.spec.output_names == ("mask",)
    assert ok.spec.metadata["output_name"] == "mask"
    assert ok.spec.metadata["spacing_mm"] == [1.0, 2.0, 3.0]


def test_nnunet_from_model_folder_requires_explicit_pickle_opt_in(tmp_path: Path) -> None:
    folder = tmp_path / "missing"
    with pytest.raises(ContractViolationError) as excinfo:
        NNUNetV2Adapter.from_model_folder(folder, name="m")
    assert "allow_unsafe_pickle=True" in str(excinfo.value)
    for bad in (1, "yes", None):
        with pytest.raises(ContractViolationError):
            NNUNetV2Adapter.from_model_folder(folder, name="m", allow_unsafe_pickle=bad)  # type: ignore[arg-type]


class FakeTorch:
    def __init__(self, fail_device: bool = False) -> None:
        self.fail_device = fail_device
        self.device_calls: list[str] = []

    def device(self, name: str) -> str:
        self.device_calls.append(name)
        if self.fail_device:
            raise ValueError("bad device")
        return f"device:{name}"


class FakeNNUnetPredictor:
    instances: ClassVar[list[FakeNNUnetPredictor]] = []

    def __init__(
        self,
        *,
        tile_step_size: float = 0.5,
        use_gaussian: bool = True,
        use_mirroring: bool = True,
        device: Any = None,
        verbose: bool = False,
        verbose_preprocessing: bool = False,
        allow_tqdm: bool = False,
    ) -> None:
        self.init_kwargs: dict[str, Any] = {
            "tile_step_size": tile_step_size,
            "use_gaussian": use_gaussian,
            "use_mirroring": use_mirroring,
            "device": device,
            "verbose": verbose,
            "verbose_preprocessing": verbose_preprocessing,
            "allow_tqdm": allow_tqdm,
        }
        self.initialized: dict[str, Any] | None = None
        self.predict_shape: tuple[int, ...] | None = None
        FakeNNUnetPredictor.instances.append(self)

    def initialize_from_trained_model_folder(
        self, *, model_folder: str, use_folds: Any, checkpoint_name: str
    ) -> None:
        self.initialized = {
            "model_folder": model_folder,
            "use_folds": use_folds,
            "checkpoint_name": checkpoint_name,
        }

    def predict_single_npy_array(
        self,
        input_image: Any,
        image_properties: Any,
        segmentation_previous_stage: Any = None,
        output_file_truncated: Any = None,
        save_or_return_probabilities: bool = False,
    ) -> Any:
        del image_properties, segmentation_previous_stage, output_file_truncated
        del save_or_return_probabilities
        self.predict_shape = tuple(int(dim) for dim in np.asarray(input_image).shape)
        return np.zeros(np.asarray(input_image).shape[1:], dtype=np.int32)


class MinimalNNUnetPredictor:
    instances: ClassVar[list[MinimalNNUnetPredictor]] = []

    def __init__(self, tile_step_size: float = 0.5, device: Any = None) -> None:
        self.received = {"tile_step_size": tile_step_size, "device": device}
        self.initialized: dict[str, Any] | None = None
        MinimalNNUnetPredictor.instances.append(self)

    def initialize_from_trained_model_folder(
        self, model_folder: str, use_folds: Any, checkpoint_name: str
    ) -> None:
        self.initialized = {
            "model_folder": model_folder,
            "use_folds": use_folds,
            "checkpoint_name": checkpoint_name,
        }

    def predict_single_npy_array(
        self,
        input_image: Any,
        image_properties: Any,
        segmentation_previous_stage: Any = None,
        output_file_truncated: Any = None,
        save_or_return_probabilities: bool = False,
    ) -> Any:
        del image_properties, segmentation_previous_stage, output_file_truncated
        del save_or_return_probabilities
        return np.zeros(np.asarray(input_image).shape[1:], dtype=np.int32)


class VariadicPredictor:
    instances: ClassVar[list[VariadicPredictor]] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.initialized: dict[str, Any] | None = None
        VariadicPredictor.instances.append(self)

    def initialize_from_trained_model_folder(
        self, model_folder: str, use_folds: Any, checkpoint_name: str
    ) -> None:
        self.initialized = {
            "model_folder": model_folder,
            "use_folds": use_folds,
            "checkpoint_name": checkpoint_name,
        }

    def predict_single_npy_array(
        self,
        input_image: Any,
        image_properties: Any,
        segmentation_previous_stage: Any = None,
        output_file_truncated: Any = None,
        save_or_return_probabilities: bool = False,
    ) -> Any:
        del image_properties, segmentation_previous_stage, output_file_truncated
        del save_or_return_probabilities
        return np.zeros(np.asarray(input_image).shape[1:], dtype=np.int32)


def _patch_nnunet(
    monkeypatch: pytest.MonkeyPatch,
    *,
    predictor_cls: Any = FakeNNUnetPredictor,
    torch_mod: Any = None,
    fail_import: str | None = None,
    include_predictor: bool = True,
) -> Any:
    real_import = importlib.import_module
    fake_torch = FakeTorch() if torch_mod is None else torch_mod

    def _fake_import(name: str, package: str | None = None) -> Any:
        if fail_import is not None and name == fail_import:
            raise ImportError("blocked")
        if name == "torch":
            return fake_torch
        if name == "nnunetv2.inference.predict_from_raw_data":
            if include_predictor:
                return SimpleNamespace(nnUNetPredictor=predictor_cls)
            return SimpleNamespace()
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _fake_import)
    return fake_torch


def test_nnunet_from_model_folder_discovery_hash_and_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "model"
    (folder / "fold_0").mkdir(parents=True)
    (folder / "fold_1").mkdir()
    fold0_bytes = b"weights-fold-0"
    fold1_bytes = b"weights-fold-1"
    (folder / "fold_0" / "checkpoint_final.pth").write_bytes(fold0_bytes)
    (folder / "fold_1" / "checkpoint_final.pth").write_bytes(fold1_bytes)
    digest0 = hashlib.sha256(fold0_bytes).hexdigest()
    digest1 = hashlib.sha256(fold1_bytes).hexdigest()
    combined = aggregate_sha256([digest0, digest1])
    fake_torch = _patch_nnunet(monkeypatch)

    adapter = NNUNetV2Adapter.from_model_folder(
        folder,
        name="trained_model",
        folds=(0, 1),
        checkpoint_name="checkpoint_final.pth",
        device="cuda:0",
        tile_step_size=0.75,
        use_gaussian=False,
        use_mirroring=False,
        return_probabilities=False,
        allow_unsafe_pickle=True,
        class_names=("background", "roi"),
    )
    assert isinstance(adapter, NNUNetV2Adapter)
    assert fake_torch.device_calls == ["cuda:0"]
    predictor = FakeNNUnetPredictor.instances[-1]
    assert predictor.initialized is not None
    assert Path(predictor.initialized["model_folder"]) == folder
    assert predictor.initialized["use_folds"] == (0, 1)
    assert predictor.initialized["checkpoint_name"] == "checkpoint_final.pth"
    assert predictor.init_kwargs["device"] == "device:cuda:0"
    assert predictor.init_kwargs["tile_step_size"] == 0.75
    assert predictor.init_kwargs["use_gaussian"] is False
    assert predictor.init_kwargs["use_mirroring"] is False
    spec = adapter.spec
    assert spec.name == "trained_model"
    assert spec.adapter == "nnunet_v2"
    assert spec.checkpoint_sha256 == combined
    assert spec.class_names == ("background", "roi")
    assert spec.metadata["device"] == "cuda:0"
    assert spec.metadata["checkpoint_name"] == "checkpoint_final.pth"
    assert spec.metadata["checkpoint_count"] == 2
    assert spec.metadata["checkpoint_sha256"] == combined
    assert spec.metadata["tile_step_size"] == 0.75
    assert spec.metadata["use_gaussian"] is False
    assert spec.metadata["use_mirroring"] is False
    assert spec.metadata["folds"] == [0, 1]
    assert spec.metadata["return_probabilities"] is False
    assert ModelCapability.PREDICT in spec.capabilities
    assert ModelCapability.PROBABILITIES not in spec.capabilities

    img = _image(np.ones((2, 3, 3), dtype=np.float32))
    bundle = adapter.predict(img)
    assert predictor.predict_shape == (1, 2, 3, 3)
    assert bundle.lineage[-1].parameters["checkpoint_sha256"] == combined
    assert bundle.lineage[-1].parameters["folds"] == [0, 1]
    assert bundle.lineage[-1].parameters["predictor_class"] == "FakeNNUnetPredictor"
    json.dumps(bundle.to_dict(), allow_nan=False)

    single = NNUNetV2Adapter.from_model_folder(
        folder, name="single", folds=(0,), allow_unsafe_pickle=True
    )
    assert single.spec.checkpoint_sha256 == digest0
    assert single.spec.metadata["checkpoint_count"] == 1
    single_init = FakeNNUnetPredictor.instances[-1].initialized
    assert single_init is not None
    assert single_init["use_folds"] == (0,)

    all_adapter = NNUNetV2Adapter.from_model_folder(
        folder, name="all", folds=("all",), allow_unsafe_pickle=True
    )
    assert all_adapter.spec.checkpoint_sha256 == combined
    all_init = FakeNNUnetPredictor.instances[-1].initialized
    assert all_init is not None
    assert all_init["use_folds"] is None
    assert all_adapter.spec.metadata["folds"] == ["all"]


def test_nnunet_from_model_folder_direct_checkpoint_and_string_folds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "direct"
    folder.mkdir()
    payload = b"direct-weights"
    (folder / "model.pth").write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    _patch_nnunet(monkeypatch)

    direct = NNUNetV2Adapter.from_model_folder(
        folder, name="direct", folds=(0,), checkpoint_name="model.pth", allow_unsafe_pickle=True
    )
    assert direct.spec.checkpoint_sha256 == digest
    direct_all = NNUNetV2Adapter.from_model_folder(
        folder,
        name="direct_all",
        folds=("all",),
        checkpoint_name="model.pth",
        allow_unsafe_pickle=True,
    )
    assert direct_all.spec.checkpoint_sha256 == digest
    direct_init = FakeNNUnetPredictor.instances[-1].initialized
    assert direct_init is not None
    assert direct_init["use_folds"] is None

    str_folder = tmp_path / "strfold"
    (str_folder / "fold_0").mkdir(parents=True)
    (str_folder / "fold_0" / "checkpoint_final.pth").write_bytes(payload)
    str_adapter = NNUNetV2Adapter.from_model_folder(
        str_folder, name="strfold", folds=("0",), allow_unsafe_pickle=True
    )
    assert str_adapter.spec.checkpoint_sha256 == digest
    assert str_adapter.spec.metadata["folds"] == ["0"]
    str_init = FakeNNUnetPredictor.instances[-1].initialized
    assert str_init is not None
    assert str_init["use_folds"] == (0,)

    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(InputError):
        NNUNetV2Adapter.from_model_folder(empty, name="m", allow_unsafe_pickle=True)
    with pytest.raises(InputError):
        NNUNetV2Adapter.from_model_folder(empty, name="m", folds=("all",), allow_unsafe_pickle=True)
    partial = tmp_path / "partial"
    (partial / "fold_0").mkdir(parents=True)
    (partial / "fold_0" / "checkpoint_final.pth").write_bytes(payload)
    with pytest.raises(InputError) as excinfo:
        NNUNetV2Adapter.from_model_folder(partial, name="m", folds=(0, 1), allow_unsafe_pickle=True)
    assert "1" in str(excinfo.value)
    with pytest.raises(InputError):
        NNUNetV2Adapter.from_model_folder(tmp_path / "nope", name="m", allow_unsafe_pickle=True)

    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter.from_model_folder(folder, name="", allow_unsafe_pickle=True)
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter.from_model_folder(
            folder, name="m", checkpoint_name="", allow_unsafe_pickle=True
        )
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter.from_model_folder(folder, name="m", device=" ", allow_unsafe_pickle=True)
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter.from_model_folder(folder, name="m", folds=(), allow_unsafe_pickle=True)
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter.from_model_folder(
            folder, name="m", allow_unsafe_pickle=True, tile_step_size=2.0
        )
    with pytest.raises(ContractViolationError):
        NNUNetV2Adapter.from_model_folder(
            folder,
            name="m",
            allow_unsafe_pickle=True,
            use_gaussian=1,  # type: ignore[arg-type]
        )


def test_nnunet_from_model_folder_checkpoint_name_and_symlink_containment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "model"
    (folder / "fold_0").mkdir(parents=True)
    (folder / "fold_0" / "checkpoint_final.pth").write_bytes(b"weights")
    outside = tmp_path / "outside.pth"
    outside.write_bytes(b"outside")
    _patch_nnunet(monkeypatch)
    before = len(FakeNNUnetPredictor.instances)

    bad_names: list[Any] = [
        "",
        "   ",
        " checkpoint_final.pth ",
        "/etc/passwd",
        str(outside),
        "../outside.pth",
        "sub/checkpoint_final.pth",
        "sub\\checkpoint_final.pth",
        ".",
        "..",
        "C:\\checkpoint_final.pth",
        "C:checkpoint_final.pth",
        "\x00checkpoint.pth",
    ]
    for bad_name in bad_names:
        with pytest.raises(ContractViolationError):
            NNUNetV2Adapter.from_model_folder(
                folder,
                name="m",
                checkpoint_name=bad_name,
                allow_unsafe_pickle=True,
            )
    assert len(FakeNNUnetPredictor.instances) == before

    symlink_model = tmp_path / "symlink_model"
    (symlink_model / "fold_0").mkdir(parents=True)
    link = symlink_model / "fold_0" / "checkpoint_final.pth"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks are unavailable on this platform")
    with pytest.raises(ContractViolationError) as excinfo:
        NNUNetV2Adapter.from_model_folder(
            symlink_model,
            name="m",
            allow_unsafe_pickle=True,
        )
    assert "outside model_folder" in str(excinfo.value)
    assert len(FakeNNUnetPredictor.instances) == before


def test_nnunet_from_model_folder_error_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "m"
    (folder / "fold_0").mkdir(parents=True)
    (folder / "fold_0" / "checkpoint_final.pth").write_bytes(b"w")

    _patch_nnunet(monkeypatch, fail_import="nnunetv2.inference.predict_from_raw_data")
    with pytest.raises(UnsupportedInputError) as excinfo:
        NNUNetV2Adapter.from_model_folder(folder, name="m", allow_unsafe_pickle=True)
    assert "nnunetv2" in str(excinfo.value)

    _patch_nnunet(monkeypatch, fail_import="torch")
    with pytest.raises(UnsupportedInputError):
        NNUNetV2Adapter.from_model_folder(folder, name="m", allow_unsafe_pickle=True)

    _patch_nnunet(monkeypatch, include_predictor=False)
    with pytest.raises(UnsupportedInputError) as excinfo:
        NNUNetV2Adapter.from_model_folder(folder, name="m", allow_unsafe_pickle=True)
    assert "nnUNetPredictor" in str(excinfo.value)

    _patch_nnunet(monkeypatch, torch_mod=FakeTorch(fail_device=True))
    with pytest.raises(InputError):
        NNUNetV2Adapter.from_model_folder(folder, name="m", allow_unsafe_pickle=True)

    class BrokenPredictor:
        def __init__(self, **kwargs: Any) -> None:
            raise RuntimeError("boom")

        def predict_single_npy_array(self, *args: Any, **kwargs: Any) -> Any:
            return None

    _patch_nnunet(monkeypatch, predictor_cls=BrokenPredictor)
    with pytest.raises(InputError) as excinfo:
        NNUNetV2Adapter.from_model_folder(folder, name="m", allow_unsafe_pickle=True)
    assert "boom" in str(excinfo.value)

    class MissingInit:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def predict_single_npy_array(self, *args: Any, **kwargs: Any) -> Any:
            return None

    _patch_nnunet(monkeypatch, predictor_cls=MissingInit)
    with pytest.raises(InputError) as excinfo:
        NNUNetV2Adapter.from_model_folder(folder, name="m", allow_unsafe_pickle=True)
    assert "initialize_from_trained_model_folder" in str(excinfo.value)

    class FailingInit:
        def __init__(self, **kwargs: Any) -> None:
            pass

        def initialize_from_trained_model_folder(self, **kwargs: Any) -> None:
            raise RuntimeError("init failed")

        def predict_single_npy_array(self, *args: Any, **kwargs: Any) -> Any:
            return None

    _patch_nnunet(monkeypatch, predictor_cls=FailingInit)
    with pytest.raises(InputError) as excinfo:
        NNUNetV2Adapter.from_model_folder(folder, name="m", allow_unsafe_pickle=True)
    assert "init failed" in str(excinfo.value)

    _patch_nnunet(monkeypatch, predictor_cls=MinimalNNUnetPredictor)
    minimal = NNUNetV2Adapter.from_model_folder(
        folder, name="min", allow_unsafe_pickle=True, device="cpu", tile_step_size=0.6
    )
    received = MinimalNNUnetPredictor.instances[-1].received
    assert set(received) == {"tile_step_size", "device"}
    assert received["tile_step_size"] == 0.6
    assert received["device"] == "device:cpu"
    assert minimal.spec.metadata["use_gaussian"] is True

    _patch_nnunet(monkeypatch, predictor_cls=VariadicPredictor)
    variadic = NNUNetV2Adapter.from_model_folder(folder, name="var", allow_unsafe_pickle=True)
    assert variadic.spec.metadata["tile_step_size"] == 0.5
    assert VariadicPredictor.instances[-1].kwargs["allow_tqdm"] is False


class FakeTensor:
    def __init__(self, arr: Any) -> None:
        self.arr = np.asarray(arr)

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.arr


def _fake_torch() -> Any:
    class NoGrad:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    def as_tensor(arr: Any, device: str | None = None) -> FakeTensor:
        del device
        return FakeTensor(arr)

    def softmax(tensor: FakeTensor, dim: int = 1) -> FakeTensor:
        arr = tensor.arr.astype(np.float64)
        shifted = arr - np.max(arr, axis=dim, keepdims=True)
        exp = np.exp(shifted)
        out = exp / np.sum(exp, axis=dim, keepdims=True)
        return FakeTensor(out.astype(np.float32))

    def sigmoid(tensor: FakeTensor) -> FakeTensor:
        arr = 1.0 / (1.0 + np.exp(-tensor.arr.astype(np.float64)))
        return FakeTensor(arr.astype(np.float32))

    return SimpleNamespace(
        Tensor=FakeTensor,
        as_tensor=as_tensor,
        softmax=softmax,
        sigmoid=sigmoid,
        no_grad=lambda: NoGrad(),
    )


class RecordingNetwork:
    def __init__(self, outputs: Any = None) -> None:
        self.training = True
        self.to_device: str | None = None
        self.seen_shapes: list[tuple[int, ...]] = []
        self.seen_training: list[bool] = []
        self.outputs = outputs

    def to(self, device: str) -> None:
        self.to_device = device

    def eval(self) -> None:
        self.training = False

    def train(self, mode: bool = True) -> None:
        self.training = mode

    def __call__(self, x: FakeTensor) -> Any:
        self.seen_shapes.append(tuple(int(d) for d in x.arr.shape))
        self.seen_training.append(self.training)
        if self.outputs is not None:
            return self.outputs
        shape = (x.arr.shape[0], 2, *x.arr.shape[2:])
        return FakeTensor(np.full(shape, 0.25, dtype=np.float32))


class DummyNetwork:
    def __init__(self) -> None:
        self.received: dict[str, Any] | None = None

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.received = dict(state)

    def __call__(self, x: Any) -> Any:
        return x


def _make_bundle(
    tmp_path: Path,
    config_text: str = '{"network_def": {"type": "unet"}}',
    *,
    name: str = "bundle",
    checkpoint_bytes: bytes | None = b"model-weights",
    config_rel: str = "configs/inference.json",
    checkpoint_rel: str = "models/model.pt",
) -> Path:
    bundle = tmp_path / name
    config_path = bundle / config_rel
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(config_text, encoding="utf-8")
    if checkpoint_bytes is not None:
        checkpoint_path = bundle / checkpoint_rel
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        checkpoint_path.write_bytes(checkpoint_bytes)
    return bundle


def test_load_monai_bundle_adapter_parser_factory_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_text = '{"network_def": {"type": "unet", "channels": 2}}'
    checkpoint_bytes = b"monai-model-bytes"
    bundle = _make_bundle(tmp_path, config_text, checkpoint_bytes=checkpoint_bytes)
    config_digest = hashlib.sha256(config_text.encode()).hexdigest()
    checkpoint_digest = hashlib.sha256(checkpoint_bytes).hexdigest()
    network = DummyNetwork()
    seen: dict[str, Any] = {}

    def fake_import(name: str, package: str | None = None) -> Any:
        del name, package
        raise AssertionError("import_module must not run when parser_factory is injected")

    monkeypatch.setattr(importlib, "import_module", fake_import)

    def parser_factory(*, config_files: list[str]) -> Any:
        seen["config_files"] = list(config_files)

        class Parser:
            def get_parsed_content(self, key: str) -> Any:
                seen["key"] = key
                return network

        return Parser()

    adapter = load_monai_bundle_adapter(
        bundle,
        name="bundle_model",
        task="segmentation",
        network_key="network_def",
        checkpoint_relpath="models/model.pt",
        device="cpu",
        parser_factory=parser_factory,
        output_name="roi_probs",
        output_kind="probabilities",
        class_names=("bg", "target"),
    )
    assert isinstance(adapter, MonaiBundleAdapter)
    assert seen["config_files"] == [str((bundle / "configs" / "inference.json").resolve())]
    assert seen["key"] == "network_def"
    spec = adapter.spec
    assert spec.name == "bundle_model"
    assert spec.adapter == "monai_bundle"
    assert spec.framework == "monai"
    assert spec.task == ModelTask.SEGMENTATION
    assert spec.checkpoint_sha256 == checkpoint_digest
    assert spec.class_names == ("bg", "target")
    assert spec.output_names == ("roi_probs",)
    assert spec.metadata["bundle_config_files"] == ["configs/inference.json"]
    assert spec.metadata["config_sha256"] == {"configs/inference.json": config_digest}
    assert spec.metadata["network_key"] == "network_def"
    assert spec.metadata["trust_bundle_code"] is False
    assert spec.metadata["weights_loaded"] is False
    assert spec.metadata["weights_only"] is None
    assert spec.metadata["checkpoint_relpath"] == "models/model.pt"
    assert spec.metadata["checkpoint_sha256"] == checkpoint_digest
    assert spec.metadata["network_class"] == "DummyNetwork"
    assert spec.metadata["output_kind"] == "probabilities"
    caps = adapter.capabilities()
    assert ModelCapability.PREDICT in caps
    assert ModelCapability.PROBABILITIES in caps
    assert ModelCapability.LOGITS not in caps
    json.dumps(spec.to_dict(), allow_nan=False)

    adapter2 = MonaiModelAdapter.from_bundle(
        bundle, name="bundle_model", parser_factory=parser_factory
    )
    assert isinstance(adapter2, MonaiBundleAdapter)
    assert adapter2.spec.checkpoint_sha256 == checkpoint_digest

    extra_text = '{"postprocessing": []}'
    (bundle / "configs" / "extra.json").write_text(extra_text, encoding="utf-8")
    configs = ("configs/inference.json", "configs/extra.json")
    adapter3 = MonaiBundleAdapter.from_bundle(
        bundle, name="multi_config", config_files=configs, parser_factory=parser_factory
    )
    assert adapter3.spec.metadata["bundle_config_files"] == list(configs)
    assert adapter3.spec.metadata["config_sha256"] == {
        "configs/inference.json": config_digest,
        "configs/extra.json": hashlib.sha256(extra_text.encode()).hexdigest(),
    }

    adapter4 = MonaiBundleAdapter.from_bundle(
        bundle, name="no_ckpt", checkpoint_relpath=None, parser_factory=parser_factory
    )
    assert adapter4.spec.checkpoint_sha256 is None
    assert adapter4.spec.metadata["checkpoint_sha256"] is None
    assert adapter4.spec.metadata["checkpoint_relpath"] is None
    assert adapter4.spec.metadata["weights_loaded"] is False


@pytest.mark.parametrize(
    ("config_text", "expected_marker", "config_rel"),
    [
        ('{"network_def": {"_target_": "pkg.Net"}}', "_target_", "configs/inference.json"),
        (
            '{"network_def": {"nested": [{"path": "$monai.networks"}]}}',
            "$",
            "configs/inference.json",
        ),
        ('{"network_def": {"path": "%other.json#net"}}', "%", "configs/inference.json"),
        ("network_def:\n  _target_: pkg.Net\n", "_target_", "configs/inference.yaml"),
        ("network_def:\n  path: '$monai.networks'\n", "$", "configs/inference.yaml"),
        ("network_def:\n  path: '%other.json#net'\n", "%", "configs/inference.yaml"),
    ],
)
def test_monai_bundle_security_gate_rejects_untrusted_config(
    tmp_path: Path, config_text: str, expected_marker: str, config_rel: str
) -> None:
    if config_rel.endswith((".yaml", ".yml")):
        pytest.importorskip("yaml")
    bundle = _make_bundle(tmp_path, config_text, config_rel=config_rel)
    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(bundle, name="m", config_files=(config_rel,))
    message = str(excinfo.value)
    assert "trust_bundle_code=True" in message
    assert expected_marker in message


def test_monai_bundle_security_gate_multiple_configs_and_trusted(tmp_path: Path) -> None:
    pytest.importorskip("yaml")
    bundle = _make_bundle(tmp_path, '{"network_def": {"type": "unet"}}')
    (bundle / "configs" / "second.yaml").write_text(
        "network_def:\n  _target_: pkg.Net\n  expr: '$monai'\n", encoding="utf-8"
    )
    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(
            bundle, name="m", config_files=("configs/inference.json", "configs/second.yaml")
        )
    message = str(excinfo.value)
    assert "configs/second.yaml" in message
    assert "_target_" in message
    assert "$" in message

    network = DummyNetwork()
    called_configs: list[str] = []

    def factory(*, config_files: list[str]) -> Any:
        called_configs.extend(config_files)

        class Parser:
            def get_parsed_content(self, key: str) -> Any:
                del key
                return network

        return Parser()

    adapter = load_monai_bundle_adapter(
        bundle,
        name="trusted",
        config_files=("configs/inference.json", "configs/second.yaml"),
        trust_bundle_code=True,
        parser_factory=factory,
    )
    assert adapter.spec.metadata["trust_bundle_code"] is True
    assert len(called_configs) == 2

    bundle2 = _make_bundle(
        tmp_path, '{"network_def": {"_target_": "pkg.Net"}}', name="bundle2", checkpoint_bytes=None
    )
    with pytest.raises(ContractViolationError):
        load_monai_bundle_adapter(bundle2, name="m")


def test_monai_bundle_path_traversal_and_argument_validation(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path)
    outside = tmp_path / "outside.pt"
    outside.write_bytes(b"evil")
    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(bundle, name="m", checkpoint_relpath="../outside.pt")
    assert "path traversal" in str(excinfo.value)
    with pytest.raises(ContractViolationError):
        load_monai_bundle_adapter(bundle, name="m", checkpoint_relpath=str(outside))
    with pytest.raises(ContractViolationError):
        load_monai_bundle_adapter(bundle, name="m", checkpoint_relpath="models/../../outside.pt")
    with pytest.raises(ContractViolationError):
        load_monai_bundle_adapter(bundle, name="m", config_files=("../outside.pt",))
    with pytest.raises(ContractViolationError):
        load_monai_bundle_adapter(
            bundle, name="m", config_files=(str(bundle / "configs" / "inference.json"),)
        )

    with pytest.raises(InputError):
        load_monai_bundle_adapter(tmp_path / "missing", name="m")
    file_path = tmp_path / "not_a_dir.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(InputError):
        load_monai_bundle_adapter(file_path, name="m")
    with pytest.raises(InputError):
        load_monai_bundle_adapter(bundle, name="m", config_files=("configs/missing.json",))
    with pytest.raises(InputError):
        load_monai_bundle_adapter(bundle, name="m", checkpoint_relpath="models/missing.pt")
    bad_text = bundle / "configs" / "bad.json"
    bad_text.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(InputError):
        load_monai_bundle_adapter(bundle, name="m", config_files=("configs/bad.json",))

    invalid_kwargs: list[dict[str, Any]] = [
        {"name": ""},
        {"name": "m", "network_key": ""},
        {"name": "m", "device": ""},
        {"name": "m", "trust_bundle_code": 1},
        {"name": "m", "allow_unsafe_pickle": "yes"},
        {"name": "m", "parser_factory": 5},
        {"name": "m", "config_files": ()},
        {"name": "m", "config_files": ("",)},
        {"name": "m", "config_files": (5,)},
        {"name": "m", "checkpoint_relpath": ""},
        {"name": "m", "checkpoint_relpath": 5},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ContractViolationError):
            load_monai_bundle_adapter(bundle, **kwargs)


def test_monai_bundle_parser_and_network_error_paths(tmp_path: Path) -> None:
    bundle = _make_bundle(tmp_path)

    def failing_factory(*, config_files: list[str]) -> Any:
        del config_files
        raise RuntimeError("parser boom")

    with pytest.raises(RuntimeError):
        load_monai_bundle_adapter(bundle, name="m", parser_factory=failing_factory)

    def parser_no_getter(*, config_files: list[str]) -> Any:
        del config_files
        return object()

    with pytest.raises(InputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="m", parser_factory=parser_no_getter)
    assert "get_parsed_content" in str(excinfo.value)

    class RaisingParser:
        def get_parsed_content(self, key: str) -> Any:
            del key
            raise RuntimeError("key fail")

    def raising_factory(*, config_files: list[str]) -> Any:
        del config_files
        return RaisingParser()

    with pytest.raises(InputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="m", parser_factory=raising_factory)
    assert "key fail" in str(excinfo.value)

    class NoneParser:
        def get_parsed_content(self, key: str) -> Any:
            del key
            return None

    def none_factory(*, config_files: list[str]) -> Any:
        del config_files
        return NoneParser()

    with pytest.raises(InputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="m", parser_factory=none_factory)
    assert "resolved to None" in str(excinfo.value)

    class ValueParser:
        def get_parsed_content(self, key: str) -> Any:
            del key
            return 5

    def value_factory(*, config_files: list[str]) -> Any:
        del config_files
        return ValueParser()

    with pytest.raises(InputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="m", parser_factory=value_factory)
    assert "callable" in str(excinfo.value)


@pytest.mark.parametrize(
    ("config_text", "expected_marker", "decoded"),
    [
        (
            'network_def:\n  "\\u005ftarget\\u005f": "os.system"\n',
            "_target_",
            {"network_def": {"_target_": "os.system"}},
        ),
        (
            'network_def:\n  val: "\\x24import os"\n',
            "$",
            {"network_def": {"val": "$import os"}},
        ),
        (
            'network_def:\n  val: "%other.json#net"\n',
            "%",
            {"network_def": {"val": "%other.json#net"}},
        ),
    ],
)
def test_monai_bundle_yaml_escapes_and_macros_rejected_before_parser(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    config_text: str,
    expected_marker: str,
    decoded: dict[str, Any],
) -> None:
    try:
        yaml_mod: Any = importlib.import_module("yaml")
    except ImportError:

        class FakeYaml:
            @staticmethod
            def safe_load(raw_text: str) -> Any:
                del raw_text
                return decoded

        yaml_mod = FakeYaml
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "yaml":
            return yaml_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    bundle = _make_bundle(
        tmp_path, config_text, config_rel="configs/inference.yaml", checkpoint_bytes=None
    )
    parser_calls: list[Any] = []

    def parser_factory(*, config_files: list[str]) -> Any:
        parser_calls.append(config_files)
        raise AssertionError("parser_factory must not run before config safety gate")

    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(
            bundle,
            name="m",
            config_files=("configs/inference.yaml",),
            checkpoint_relpath=None,
            parser_factory=parser_factory,
        )
    message = str(excinfo.value)
    assert expected_marker in message
    assert "trust_bundle_code=True" in message
    assert "ConfigExpression" in message
    assert "macro" in message
    assert parser_calls == []


def test_monai_bundle_yaml_cyclic_alias_and_deep_nesting_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_text = "network_def: &a [*a]\n"
    bundle = _make_bundle(
        tmp_path,
        config_text,
        config_rel="configs/inference.yaml",
        checkpoint_bytes=None,
    )
    try:
        yaml_mod: Any = importlib.import_module("yaml")
    except ImportError:
        cyclic: list[Any] = []
        cyclic.append(cyclic)

        class FakeYaml:
            @staticmethod
            def safe_load(raw_text: str) -> Any:
                del raw_text
                return {"network_def": cyclic}

        yaml_mod = FakeYaml
    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "yaml":
            return yaml_mod
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)

    def failing_parser_factory(*, config_files: list[str]) -> Any:
        del config_files
        raise AssertionError("parser must not run")

    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(
            bundle,
            name="m",
            config_files=("configs/inference.yaml",),
            checkpoint_relpath=None,
            parser_factory=failing_parser_factory,
        )
    assert "cyclic_reference" in str(excinfo.value)
    assert "trust_bundle_code=True" in str(excinfo.value)

    deep: Any = "leaf"
    for _ in range(100):
        deep = [deep]

    class DeepYaml:
        @staticmethod
        def safe_load(raw_text: str) -> Any:
            del raw_text
            return {"network_def": deep}

    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: DeepYaml if name == "yaml" else real_import(name, package),
    )
    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(
            bundle,
            name="m",
            config_files=("configs/inference.yaml",),
            checkpoint_relpath=None,
        )
    assert "excessive_nesting" in str(excinfo.value)
    assert "trust_bundle_code=True" in str(excinfo.value)


def test_monai_bundle_yaml_fails_closed_without_pyyaml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _make_bundle(
        tmp_path,
        "network_def:\n  type: unet\n",
        config_rel="configs/inference.yaml",
        checkpoint_bytes=None,
    )
    real_import = importlib.import_module

    def blocked_import(name: str, package: str | None = None) -> Any:
        if name == "yaml":
            raise ImportError("blocked yaml")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", blocked_import)
    parser_calls: list[Any] = []

    def parser_factory(*, config_files: list[str]) -> Any:
        parser_calls.append(config_files)
        return object()

    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(
            bundle,
            name="m",
            config_files=("configs/inference.yaml",),
            checkpoint_relpath=None,
            parser_factory=parser_factory,
        )
    message = str(excinfo.value)
    assert "PyYAML" in message
    assert "trust_bundle_code=True" in message
    assert parser_calls == []


def test_monai_bundle_unknown_config_extension_fails_closed(tmp_path: Path) -> None:
    bundle = _make_bundle(
        tmp_path,
        "network_def: static\n",
        config_rel="configs/inference.txt",
        checkpoint_bytes=None,
    )
    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(
            bundle,
            name="m",
            config_files=("configs/inference.txt",),
            checkpoint_relpath=None,
        )
    message = str(excinfo.value)
    assert "unsupported extension" in message
    assert ".txt" in message
    assert "trust_bundle_code=True" in message


def test_monai_bundle_yaml_comment_is_ignored_by_structured_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config_text = "network_def:\n  type: unet\n# cost: $10\n"
    bundle = _make_bundle(
        tmp_path,
        config_text,
        config_rel="configs/inference.yaml",
        checkpoint_bytes=None,
    )
    seen: dict[str, Any] = {}

    class FakeYaml:
        @staticmethod
        def safe_load(raw_text: str) -> Any:
            seen["raw_text"] = raw_text
            return {"network_def": {"type": "unet"}}

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "yaml":
            return FakeYaml
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    network = DummyNetwork()

    def parser_factory(*, config_files: list[str]) -> Any:
        seen["config_files"] = list(config_files)

        class Parser:
            def get_parsed_content(self, key: str) -> Any:
                assert key == "network_def"
                return network

        return Parser()

    adapter = load_monai_bundle_adapter(
        bundle,
        name="yaml_comment",
        config_files=("configs/inference.yaml",),
        checkpoint_relpath=None,
        parser_factory=parser_factory,
    )
    assert seen["raw_text"] == config_text
    assert "# cost: $10" in seen["raw_text"]
    assert len(seen["config_files"]) == 1
    assert adapter.spec.metadata["bundle_config_files"] == ["configs/inference.yaml"]


def test_monai_bundle_malformed_json_and_yaml_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_json = _make_bundle(
        tmp_path,
        '{"network_def": ',
        name="bad_json",
        config_rel="configs/inference.json",
        checkpoint_bytes=None,
    )
    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(bad_json, name="m", checkpoint_relpath=None)
    assert "not valid JSON" in str(excinfo.value)
    assert "trust_bundle_code=True" in str(excinfo.value)

    bad_yaml = _make_bundle(
        tmp_path,
        "network_def:\n  type: unet\n",
        name="bad_yaml",
        config_rel="configs/inference.yaml",
        checkpoint_bytes=None,
    )

    class RaisingYaml:
        @staticmethod
        def safe_load(raw_text: str) -> Any:
            del raw_text
            raise RuntimeError("yaml boom")

    real_import = importlib.import_module

    def fake_import(name: str, package: str | None = None) -> Any:
        if name == "yaml":
            return RaisingYaml
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(
            bad_yaml,
            name="m",
            config_files=("configs/inference.yaml",),
            checkpoint_relpath=None,
        )
    message = str(excinfo.value)
    assert "yaml.safe_load" in message
    assert "yaml boom" in message
    assert "trust_bundle_code=True" in message

    class MissingSafeLoadYaml:
        pass

    def fake_import_no_safe_load(name: str, package: str | None = None) -> Any:
        if name == "yaml":
            return MissingSafeLoadYaml
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", fake_import_no_safe_load)
    with pytest.raises(ContractViolationError) as excinfo:
        load_monai_bundle_adapter(
            bad_yaml,
            name="m",
            config_files=("configs/inference.yaml",),
            checkpoint_relpath=None,
        )
    assert "safe_load" in str(excinfo.value)
    assert "trust_bundle_code=True" in str(excinfo.value)


def test_monai_bundle_default_loader_import_and_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint_bytes = b"state-bytes"
    bundle = _make_bundle(tmp_path, checkpoint_bytes=checkpoint_bytes)
    checkpoint_path = (bundle / "models" / "model.pt").resolve()
    config_path = (bundle / "configs" / "inference.json").resolve()
    digest = hashlib.sha256(checkpoint_bytes).hexdigest()

    class FakeNetwork:
        def __init__(self) -> None:
            self.states: list[dict[str, Any]] = []

        def load_state_dict(self, state: dict[str, Any]) -> None:
            self.states.append(dict(state))

        def __call__(self, x: Any) -> Any:
            return x

    class FakeConfigParser:
        created: ClassVar[list[FakeConfigParser]] = []

        def __init__(self, *, config_files: list[str]) -> None:
            self.config_files = list(config_files)
            self.network = FakeNetwork()
            self.requested: list[str] = []
            FakeConfigParser.created.append(self)

        def get_parsed_content(self, key: str) -> Any:
            self.requested.append(key)
            return self.network

    class FakeTorch:
        def __init__(self) -> None:
            self.load_calls: list[dict[str, Any]] = []
            self.fail_weights_only = False
            self.fail_any = False
            self.return_value: Any = {"weight": [1.0, 2.0]}

        def load(
            self,
            path: Any,
            *,
            map_location: str | None = None,
            weights_only: bool = True,
        ) -> Any:
            self.load_calls.append(
                {"path": path, "map_location": map_location, "weights_only": weights_only}
            )
            if self.fail_any:
                raise ValueError("load failed")
            if weights_only and self.fail_weights_only:
                raise ValueError("unsafe pickle blocked")
            return self.return_value

    def fake_import_factory(
        monai_module: Any,
        torch_module: Any,
        *,
        fail_monai: bool = False,
        fail_torch: bool = False,
    ) -> Any:
        real_import = importlib.import_module

        def _fake(name: str, package: str | None = None) -> Any:
            if name == "monai.bundle":
                if fail_monai:
                    raise ImportError("no monai")
                return monai_module
            if name == "torch":
                if fail_torch:
                    raise ImportError("no torch")
                return torch_module
            return real_import(name, package)

        return _fake

    monai_mod = SimpleNamespace(ConfigParser=FakeConfigParser)
    torch_mod = FakeTorch()
    monkeypatch.setattr(importlib, "import_module", fake_import_factory(monai_mod, torch_mod))

    adapter = load_monai_bundle_adapter(bundle, name="loaded")
    parser = FakeConfigParser.created[-1]
    assert parser.config_files == [str(config_path)]
    assert parser.requested == ["network_def"]
    assert parser.network.states == [{"weight": [1.0, 2.0]}]
    assert torch_mod.load_calls == [
        {"path": checkpoint_path, "map_location": "cpu", "weights_only": True}
    ]
    meta = adapter.spec.metadata
    assert meta["weights_loaded"] is True
    assert meta["weights_only"] is True
    assert adapter.spec.checkpoint_sha256 == digest

    torch_mod.load_calls.clear()
    torch_mod.fail_weights_only = True
    with pytest.raises(UnsupportedInputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="unsafe_refused")
    assert "allow_unsafe_pickle=True" in str(excinfo.value)
    assert len(torch_mod.load_calls) == 1

    unsafe_adapter = load_monai_bundle_adapter(bundle, name="unsafe_ok", allow_unsafe_pickle=True)
    assert [call["weights_only"] for call in torch_mod.load_calls] == [True, True, False]
    assert unsafe_adapter.spec.metadata["weights_only"] is False
    assert unsafe_adapter.spec.metadata["weights_loaded"] is True

    torch_mod.fail_any = True
    with pytest.raises(InputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="both_fail", allow_unsafe_pickle=True)
    assert "load failed" in str(excinfo.value)
    torch_mod.fail_any = False
    torch_mod.fail_weights_only = False

    torch_mod.return_value = [1, 2, 3]
    with pytest.raises(UnsupportedInputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="bad_state")
    assert "state_dict" in str(excinfo.value)
    torch_mod.return_value = {"weight": [1.0]}

    class FailLoadNetwork(FakeNetwork):
        def load_state_dict(self, state: dict[str, Any]) -> None:
            del state
            raise RuntimeError("shape mismatch")

    class FailingParser(FakeConfigParser):
        def __init__(self, *, config_files: list[str]) -> None:
            super().__init__(config_files=config_files)
            self.network = FailLoadNetwork()

    monkeypatch.setattr(
        importlib,
        "import_module",
        fake_import_factory(SimpleNamespace(ConfigParser=FailingParser), torch_mod),
    )
    with pytest.raises(InputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="load_fail")
    assert "shape mismatch" in str(excinfo.value)

    class BrokenParser:
        def __init__(self, *, config_files: list[str]) -> None:
            del config_files
            raise RuntimeError("ctor boom")

    monkeypatch.setattr(
        importlib,
        "import_module",
        fake_import_factory(SimpleNamespace(ConfigParser=BrokenParser), torch_mod),
    )
    with pytest.raises(InputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="ctor_fail")
    assert "ctor boom" in str(excinfo.value)

    monkeypatch.setattr(
        importlib, "import_module", fake_import_factory(None, torch_mod, fail_monai=True)
    )
    with pytest.raises(UnsupportedInputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="no_monai")
    assert "pynumbra[monai]" in str(excinfo.value)

    monkeypatch.setattr(
        importlib, "import_module", fake_import_factory(SimpleNamespace(), torch_mod)
    )
    with pytest.raises(UnsupportedInputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="no_parser_cls")
    assert "ConfigParser" in str(excinfo.value)

    monkeypatch.setattr(
        importlib, "import_module", fake_import_factory(monai_mod, torch_mod, fail_torch=True)
    )
    with pytest.raises(UnsupportedInputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="no_torch")
    assert "pynumbra[monai]" in str(excinfo.value)

    delegate = fake_import_factory(monai_mod, torch_mod)

    def fail_torch_only(name: str, package: str | None = None) -> Any:
        if name == "torch":
            raise AssertionError("torch should not be imported")
        return delegate(name, package)

    monkeypatch.setattr(importlib, "import_module", fail_torch_only)
    no_ckpt = load_monai_bundle_adapter(bundle, name="no_ckpt", checkpoint_relpath=None)
    assert no_ckpt.spec.metadata["weights_loaded"] is False
    assert no_ckpt.spec.checkpoint_sha256 is None


def test_monai_bundle_default_loader_modern_parser_read_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle = _make_bundle(tmp_path, checkpoint_bytes=None)
    config_path = str((bundle / "configs" / "inference.json").resolve())
    created: list[Any] = []

    class ModernConfigParser:
        def __init__(self) -> None:
            self.config_files: list[str] = []
            self.network = DummyNetwork()
            created.append(self)

        def read_config(self, config_files: list[str]) -> None:
            self.config_files.extend(config_files)

        def get_parsed_content(self, key: str) -> Any:
            assert key == "network_def"
            return self.network

    def fake_import(name: str, package: str | None = None) -> Any:
        del package
        if name == "monai.bundle":
            return SimpleNamespace(ConfigParser=ModernConfigParser)
        raise AssertionError(f"unexpected import: {name}")

    monkeypatch.setattr(importlib, "import_module", fake_import)
    adapter = load_monai_bundle_adapter(bundle, name="modern", checkpoint_relpath=None)
    parser = created[-1]
    assert parser.config_files == [config_path]
    assert adapter.spec.metadata["network_class"] == "DummyNetwork"
    assert adapter.spec.metadata["weights_loaded"] is False

    class NoReadConfigParser:
        def get_parsed_content(self, key: str) -> Any:
            del key
            return DummyNetwork()

    monkeypatch.setattr(
        importlib,
        "import_module",
        lambda name, package=None: SimpleNamespace(ConfigParser=NoReadConfigParser),
    )
    with pytest.raises(InputError) as excinfo:
        load_monai_bundle_adapter(bundle, name="no_read_config", checkpoint_relpath=None)
    assert "read_config" in str(excinfo.value)


def test_monai_bundle_real_monai_integration(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("monai")
    bundle = tmp_path / "real_bundle"
    config_dir = bundle / "configs"
    model_dir = bundle / "models"
    config_dir.mkdir(parents=True)
    model_dir.mkdir()
    config_bytes = json.dumps(
        {
            "network_def": {
                "_target_": "torch.nn.Conv3d",
                "in_channels": 1,
                "out_channels": 1,
                "kernel_size": 1,
            }
        }
    ).encode()
    config_path = config_dir / "inference.json"
    config_path.write_bytes(config_bytes)
    checkpoint_path = model_dir / "model.pt"
    conv = torch.nn.Conv3d(1, 1, kernel_size=1)
    torch.save(conv.state_dict(), checkpoint_path)
    checkpoint_digest = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()

    adapter = load_monai_bundle_adapter(
        bundle,
        name="real_monai",
        trust_bundle_code=True,
        device="cpu",
    )
    assert isinstance(adapter, MonaiModelAdapter)
    spec = adapter.spec
    assert spec.adapter == "monai_bundle"
    assert spec.checkpoint_sha256 == checkpoint_digest
    assert spec.metadata["weights_loaded"] is True
    assert spec.metadata["weights_only"] is True
    assert spec.metadata["network_class"] == "Conv3d"
    assert spec.metadata["trust_bundle_code"] is True
    assert spec.metadata["config_sha256"] == {
        "configs/inference.json": hashlib.sha256(config_bytes).hexdigest()
    }


def test_public_instance_and_adapter_exports() -> None:
    import pynumbra
    import pynumbra.analysis as analysis_pkg
    import pynumbra.core as core_pkg
    import pynumbra.evaluation as evaluation_pkg
    import pynumbra.models as models_pkg
    from pynumbra.models import monai as monai_module

    assert analysis_pkg is not None
    assert core_pkg.Connectivity is pynumbra.Connectivity
    assert "Connectivity" in core_pkg.__all__
    for name in ("MatchCriterion", "SizeMetric", "extract_surface_voxels"):
        assert getattr(evaluation_pkg, name) is getattr(pynumbra, name)
        assert name in evaluation_pkg.__all__
        assert name in pynumbra.__all__
    for name in ("MonaiBundleAdapter", "MonaiModelAdapter", "load_monai_bundle_adapter"):
        assert getattr(models_pkg, name) is getattr(pynumbra, name)
        assert name in models_pkg.__all__
        assert name in pynumbra.__all__
    assert "MonaiModelAdapter" in monai_module.__all__
    assert MonaiModelAdapter is MonaiBundleAdapter
    assert callable(MonaiModelAdapter.from_bundle)


def test_monai_bundle_adapter_predict_modes_and_state_restore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_torch = _fake_torch()
    monkeypatch.setattr(
        "pynumbra.models.monai._import_monai", lambda: (fake_torch, SimpleNamespace())
    )
    shape = (2, 3, 4)
    arr = np.arange(24, dtype=np.float32).reshape(shape) / 24.0
    spacing = (2.0, 1.0, 0.5)
    image = _image(arr, spacing=spacing)

    network = RecordingNetwork()
    adapter = MonaiBundleAdapter(
        network,
        name="bundle_logits",
        metadata={"provenance": "unit"},
        checkpoint_sha256="a" * 64,
    )
    caps = adapter.capabilities()
    assert ModelCapability.LOGITS in caps
    assert ModelCapability.PREDICT in caps
    assert ModelCapability.PROBABILITIES not in caps
    bundle = adapter.predict(image)
    assert network.to_device == "cpu"
    assert network.training is True
    assert network.seen_training == [False]
    assert network.seen_shapes == [(1, 1, 2, 3, 4)]
    assert bundle.logits.keys() == {"output"}
    np.testing.assert_allclose(
        bundle.logits["output"], np.full((1, 2, 2, 3, 4), 0.25, dtype=np.float32)
    )
    assert bundle.probabilities == {}
    assert bundle.continuous_maps == {}
    assert bundle.geometry == image.geometry
    step = bundle.lineage[-1]
    assert step.name == "model.monai_bundle"
    assert step.parameters == {
        "model_name": "bundle_logits",
        "adapter": "monai_bundle",
        "output_kind": "logits",
        "output_name": "output",
        "device": "cpu",
        "network_key": None,
        "checkpoint_sha256": "a" * 64,
    }
    assert adapter.spec.metadata["provenance"] == "unit"
    json.dumps(bundle.to_dict(), allow_nan=False)

    class ProbNetwork:
        training = True

        def __call__(self, x: FakeTensor) -> Any:
            out = np.zeros((x.arr.shape[0], 2, *x.arr.shape[2:]), dtype=np.float32)
            out[:, 0] = 0.25
            out[:, 1] = 0.75
            return FakeTensor(out)

    probs_adapter = MonaiBundleAdapter(
        ProbNetwork(), name="bundle_probs", output_kind="probabilities", output_name="probs"
    )
    assert ModelCapability.PROBABILITIES in probs_adapter.capabilities()
    p_bundle = probs_adapter.predict(arr)
    assert p_bundle.geometry is None
    assert p_bundle.probabilities.keys() == {"probs"}
    assert p_bundle.logits == {}
    expected_probs = np.zeros((1, 2, 2, 3, 4), dtype=np.float32)
    expected_probs[:, 0] = 0.25
    expected_probs[:, 1] = 0.75
    np.testing.assert_allclose(p_bundle.probabilities["probs"], expected_probs)

    softmax_adapter = MonaiBundleAdapter(
        RecordingNetwork(), name="bundle_softmax", apply_softmax=True
    )
    assert ModelCapability.LOGITS in softmax_adapter.capabilities()
    assert ModelCapability.PROBABILITIES in softmax_adapter.capabilities()
    s_bundle = softmax_adapter.predict(image)
    assert s_bundle.logits.keys() == {"output"}
    np.testing.assert_allclose(
        s_bundle.probabilities["output"], np.full((1, 2, 2, 3, 4), 0.5, dtype=np.float32)
    )

    sigmoid_adapter = MonaiBundleAdapter(
        RecordingNetwork(), name="bundle_sigmoid", apply_sigmoid=True
    )
    sig_bundle = sigmoid_adapter.predict(image)
    expected_sig = 1.0 / (1.0 + math.exp(-0.25))
    np.testing.assert_allclose(
        sig_bundle.probabilities["output"],
        np.full((1, 2, 2, 3, 4), expected_sig, dtype=np.float32),
        rtol=1e-6,
    )

    cont_adapter = MonaiBundleAdapter(
        RecordingNetwork(),
        name="bundle_cont",
        output_kind="continuous_maps",
        output_name="distance",
    )
    assert cont_adapter.capabilities() == frozenset({ModelCapability.PREDICT})
    c_bundle = cont_adapter.predict(image)
    assert c_bundle.continuous_maps.keys() == {"distance"}
    assert c_bundle.probabilities == {}
    assert c_bundle.logits == {}

    def plain_network(x: FakeTensor) -> FakeTensor:
        shape = (x.arr.shape[0], 2, *x.arr.shape[2:])
        return FakeTensor(np.zeros(shape, dtype=np.float32))

    plain_adapter = MonaiBundleAdapter(plain_network, name="plain")
    plain_bundle = plain_adapter.predict(image)
    assert plain_bundle.logits["output"].shape == (1, 2, 2, 3, 4)

    arr5 = np.zeros((2, 3, 2, 2, 2), dtype=np.float32)
    bundle5 = MonaiBundleAdapter(RecordingNetwork(), name="five_d").predict(arr5)
    assert bundle5.logits["output"].shape == (2, 2, 2, 2, 2)

    class MapNetwork:
        training = True

        def __call__(self, x: FakeTensor) -> dict[str, FakeTensor]:
            del x
            return {
                "a": FakeTensor(np.zeros((1, 1, 2, 3, 4), dtype=np.float32)),
                "b": FakeTensor(np.ones((1, 1, 2, 3, 4), dtype=np.float32)),
            }

    map_bundle = MonaiBundleAdapter(MapNetwork(), name="mapped").predict(image)
    assert set(map_bundle.logits) == {"a", "b"}

    four_d = np.zeros((2, 2, 2, 2), dtype=np.float32)
    rec_4d = RecordingNetwork()
    four_d_bundle = MonaiBundleAdapter(rec_4d, name="four_d").predict(four_d)
    assert rec_4d.seen_shapes == [(1, 2, 2, 2, 2)]
    assert four_d_bundle.geometry is None
    with pytest.raises(InputError):
        MonaiBundleAdapter(RecordingNetwork(), name="bad").predict(
            np.zeros((2, 2), dtype=np.float32)
        )
    with pytest.raises(InputError):
        MonaiBundleAdapter(RecordingNetwork(outputs=[[1, 2]]), name="bad").predict(image)
    with pytest.raises(InputError):
        MonaiBundleAdapter(RecordingNetwork(outputs={}), name="bad").predict(image)
    with pytest.raises(InputError):
        MonaiBundleAdapter(
            RecordingNetwork(outputs={"a": np.zeros((1, 2, 3, 4))}), name="bad"
        ).predict(image)
    mixed = {
        "a": FakeTensor(np.zeros((1, 1, 2, 3, 4), dtype=np.float32)),
        "b": "not tensor",
    }
    with pytest.raises(InputError):
        MonaiBundleAdapter(RecordingNetwork(outputs=mixed), name="bad").predict(image)


def test_monai_bundle_adapter_constructor_validation() -> None:
    network = RecordingNetwork()
    with pytest.raises(InputError):
        MonaiBundleAdapter(object(), name="m")
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="")
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="m", output_name="")
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="m", output_kind="labels")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="m", apply_softmax=True, apply_sigmoid=True)
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="m", output_kind="probabilities", apply_softmax=True)
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="m", output_kind="continuous_maps", apply_sigmoid=True)
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="m", device="")
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="m", metadata=["x"])  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        MonaiBundleAdapter(network, name="m", checkpoint_sha256="not-a-sha")
    adapter = MonaiBundleAdapter(
        network,
        name="m",
        task="segmentation",
        class_names=("a", "b"),
        metadata={"k": 1},
    )
    assert adapter.spec.task == ModelTask.SEGMENTATION
    assert adapter.spec.class_names == ("a", "b")
    assert adapter.spec.checkpoint_sha256 is None
    assert adapter.spec.metadata["k"] == 1
    assert adapter.spec.metadata["network_class"] == "RecordingNetwork"
    assert adapter.spec.input_axes == ("batch", "channel", "slice", "row", "column")
    json.dumps(adapter.spec.to_dict(), allow_nan=False)
    with pytest.raises(CapabilityError):
        adapter.inspect(np.zeros((2, 2, 2), dtype=np.float32), ["x"])
    with pytest.raises(CapabilityError):
        adapter.input_gradient(np.zeros((2, 2, 2), dtype=np.float32), object())  # type: ignore[arg-type]
