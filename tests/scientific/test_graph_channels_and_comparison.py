# SPDX-License-Identifier: Apache-2.0
"""Scientific tests for executed graph tracing, channel diagnostics/ablation, and comparison."""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
import pytest

from pynumbra import (
    CallableModelAdapter,
    ModelTask,
    SpatialGeometry,
    SpatialImage,
    TargetSpec,
    compare_model_adapters,
    diagnose_layer_channels,
    run_channel_ablation,
    trace_executed_graph,
)
from pynumbra.errors import CapabilityError


def _synthetic_volume(shape: tuple[int, int, int] = (8, 12, 12), fill: float = 1.0) -> SpatialImage:
    geom = SpatialGeometry(
        shape=shape,
        affine=np.diag([2.0, 1.0, 1.0, 1.0]),
        coordinate_system="LPS",
    )
    arr = np.full(shape, fill, dtype=np.float32)
    return SpatialImage(array=arr, geometry=geom, intensity_unit="HU")


def test_trace_executed_graph_dynamic_branch_and_reused_module() -> None:
    """Verify executed order, reused module call_index, unexecuted branch, and FX fallback."""
    pytest.importorskip("torch")
    nn = importlib.import_module("torch.nn")
    from pynumbra.models.pytorch import PyTorchModelAdapter

    nn_base: type[Any] = nn.Module

    class _DynamicAndReusedNet(nn_base):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv3d(1, 2, kernel_size=1)
            self.shared = nn.Conv3d(2, 2, kernel_size=1)
            self.unused_branch = nn.Conv3d(2, 2, kernel_size=1)
            self.head = nn.Conv3d(2, 1, kernel_size=1)

        def forward(self, x: Any) -> Any:
            h = self.stem(x)
            if float(x.sum().item()) > 1e9:
                h = self.unused_branch(h)
            h = self.shared(h)
            h = self.shared(h)
            return self.head(h)

    adapter = PyTorchModelAdapter(
        _DynamicAndReusedNet(),
        name="dynamic_reused_probe",
        task=ModelTask.REGRESSION,
        output_name="pred",
    )
    graph = trace_executed_graph(adapter, _synthetic_volume(fill=0.0))

    assert graph.trace_method == "runtime_hooks"
    assert graph.fx_traceable is False
    assert "unused_branch" in graph.unexecuted_modules
    assert "shared" in graph.reused_modules()

    shared_nodes = [n for n in graph.nodes if n.module_name == "shared"]
    assert [n.call_index for n in shared_nodes] == [0, 1]
    assert len(graph.edges) >= 3
    mermaid = graph.to_mermaid()
    assert "flowchart TD" in mermaid
    assert "shared#1" in mermaid
    assert graph.to_dict()["reused_modules"] == ["shared"]


def test_trace_graph_and_channels_reject_callable_adapter() -> None:
    """Prediction-only adapters must fail capability negotiation loudly."""
    callable_adp = CallableModelAdapter(
        lambda arr: np.zeros((1, 2, *arr.shape), dtype=np.float32),
        name="blackbox",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        class_names=("bg", "fg"),
    )
    img = _synthetic_volume((4, 4, 4))
    with pytest.raises(CapabilityError, match="ACTIVATIONS"):
        trace_executed_graph(callable_adp, img)
    with pytest.raises(CapabilityError, match="ACTIVATIONS"):
        diagnose_layer_channels(callable_adp, img, layers=("stem",))

    target = TargetSpec(output_name="seg", source="logits", class_index=1, reduction="mean")
    with pytest.raises(CapabilityError, match="ACTIVATIONS"):
        run_channel_ablation(callable_adp, img, "stem", target)
    with pytest.raises(CapabilityError, match="CKA"):
        compare_model_adapters(callable_adp, callable_adp, img, layers=("stem",))


def test_diagnose_layer_channels_detects_dead_and_saturated() -> None:
    """Analytical ReLU construction yields exact dead=1.0 and saturated=True flags."""
    torch = pytest.importorskip("torch")
    nn = importlib.import_module("torch.nn")
    from pynumbra.models.pytorch import PyTorchModelAdapter

    nn_base: type[Any] = nn.Module

    class _ChannelHealthNet(nn_base):
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Conv3d(1, 3, kernel_size=1)
            self.relu = nn.ReLU()
            with torch.no_grad():
                self.conv.weight.zero_()
                self.conv.bias.copy_(torch.tensor([-50.0, 2.5, 2500.0]))

        def forward(self, x: Any) -> Any:
            return self.relu(self.conv(x))

    adapter = PyTorchModelAdapter(
        _ChannelHealthNet(),
        name="channel_health_net",
        task=ModelTask.REGRESSION,
        output_name="out",
    )
    report = diagnose_layer_channels(adapter, _synthetic_volume((4, 6, 6)), layers=("relu",))
    assert len(report.layers) == 1
    layer = report.layers[0]
    assert layer.n_channels == 3
    assert layer.dead_channel_indices == (0,)
    assert layer.saturated_channel_indices == (2,)
    assert layer.channels[0].zero_fraction == pytest.approx(1.0)
    assert layer.channels[0].is_dead is True
    assert layer.channels[1].mean == pytest.approx(2.5)
    assert layer.channels[1].is_dead is False
    assert layer.channels[2].max == pytest.approx(2500.0)
    assert layer.channels[2].is_saturated is True

    codes = {f.code for f in report.findings}
    assert "dead_channels_detected" in codes
    assert "saturated_channels_detected" in codes


def test_run_channel_ablation_analytical_and_cleans_hooks() -> None:
    """Zeroing a weighted channel produces exact analytical target drop and leaves 0 hooks."""
    torch = pytest.importorskip("torch")
    nn = importlib.import_module("torch.nn")
    from pynumbra.models.pytorch import PyTorchModelAdapter

    nn_base: type[Any] = nn.Module

    class _LinearChannelNet(nn_base):
        def __init__(self) -> None:
            super().__init__()
            self.feat = nn.Conv3d(1, 3, kernel_size=1)
            self.head = nn.Conv3d(3, 1, kernel_size=1)
            with torch.no_grad():
                self.feat.weight.zero_()
                self.feat.bias.copy_(torch.tensor([10.0, 4.0, 2.0]))
                self.head.weight.zero_()
                self.head.weight[0, 0] = 5.0
                self.head.bias.zero_()

        def forward(self, x: Any) -> Any:
            return self.head(self.feat(x))

    net = _LinearChannelNet()
    adapter = PyTorchModelAdapter(
        net,
        name="linear_ablation_net",
        task=ModelTask.REGRESSION,
        output_name="pred",
        output_kind="continuous_maps",
    )
    img = _synthetic_volume((4, 6, 6))
    target = TargetSpec(output_name="pred", source="continuous_maps", reduction="mean")

    res = run_channel_ablation(
        adapter,
        img,
        "feat",
        target,
        channels=(0, 1),
        mode="zero",
        matched_random_controls=2,
        seed=7,
    )
    assert res.baseline_scalar == pytest.approx(50.0, abs=1e-4)
    assert res.entries[0].channels == (0,)
    assert res.entries[0].ablated_scalar == pytest.approx(0.0, abs=1e-4)
    assert res.entries[0].target_delta == pytest.approx(-50.0, abs=1e-4)
    assert res.entries[0].control_delta_mean is not None
    assert res.entries[0].control_delta_std is not None
    assert res.entries[1].channels == (1,)
    assert res.entries[1].target_delta == pytest.approx(0.0, abs=1e-4)

    # Confirm zero leftover PyTorch forward hooks and untouched forward pass afterwards.
    for mod in net.modules():
        assert len(mod._forward_hooks) == 0
    after = adapter.predict(img).continuous_maps["pred"]
    assert float(np.mean(after)) == pytest.approx(50.0, abs=1e-4)


def test_compare_model_adapters_identical_vs_shifted() -> None:
    """Identical checkpoints yield diff=0, Dice=1.0, CKA=1.0; shifted alters prediction."""
    torch = pytest.importorskip("torch")
    nn = importlib.import_module("torch.nn")
    from pynumbra.models.pytorch import PyTorchModelAdapter

    nn_base: type[Any] = nn.Module

    class _SmallSegNet(nn_base):
        def __init__(self, fg_bias: float = 0.0) -> None:
            super().__init__()
            self.feat = nn.Conv3d(1, 4, kernel_size=3, padding=1)
            self.head = nn.Conv3d(4, 2, kernel_size=1)
            with torch.no_grad():
                self.feat.weight.fill_(0.05)
                self.feat.bias.copy_(torch.tensor([0.1, 0.2, 0.3, 0.4]))
                self.head.weight.fill_(0.05)
                self.head.bias.copy_(torch.tensor([0.0, fg_bias]))

        def forward(self, x: Any) -> Any:
            return self.head(self.feat(x))

    torch.manual_seed(0)
    adp_a = PyTorchModelAdapter(
        _SmallSegNet(fg_bias=0.2),
        name="ckpt_a",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        class_names=("bg", "fg"),
        apply_softmax=True,
    )
    adp_a_copy = PyTorchModelAdapter(
        _SmallSegNet(fg_bias=0.2),
        name="ckpt_a_copy",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        class_names=("bg", "fg"),
        apply_softmax=True,
    )
    adp_b = PyTorchModelAdapter(
        _SmallSegNet(fg_bias=-0.6),
        name="ckpt_b",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        class_names=("bg", "fg"),
        apply_softmax=True,
    )

    rng = np.random.default_rng(12)
    geom = SpatialGeometry(
        shape=(6, 10, 10), affine=np.eye(4, dtype=np.float64), coordinate_system="LPS"
    )
    img = SpatialImage(
        array=rng.normal(0.0, 1.0, size=(6, 10, 10)).astype(np.float32),
        geometry=geom,
        intensity_unit="HU",
    )
    target = TargetSpec(output_name="seg", source="probabilities", class_index=1, reduction="mean")

    same = compare_model_adapters(adp_a, adp_a_copy, img, target=target, layers=("feat",))
    assert same.prediction_max_abs_diff == pytest.approx(0.0, abs=1e-6)
    assert same.prediction_dice == pytest.approx(1.0)
    assert same.target_delta == pytest.approx(0.0, abs=1e-6)
    assert same.layer_cka["feat"] == pytest.approx(1.0, abs=1e-5)

    diff = compare_model_adapters(adp_a, adp_b, img, target=target, layers=("feat",))
    assert diff.prediction_max_abs_diff > 0.05
    assert diff.target_delta is not None
    assert diff.target_delta < 0.0
    assert diff.layer_cka["feat"] == pytest.approx(1.0, abs=1e-5)


def test_channels_and_comparison_edge_cases() -> None:
    """Exercise target reductions, mean-mode channel groups, CKA subsampling, and rejections."""
    from pynumbra.analysis.channels import reduce_bundle_target
    from pynumbra.errors import ContractViolationError, InputError
    from pynumbra.models import PredictionBundle

    torch = pytest.importorskip("torch")
    nn = importlib.import_module("torch.nn")
    from pynumbra.models.pytorch import PyTorchModelAdapter

    bundle = PredictionBundle(
        model_name="b",
        task=ModelTask.SEGMENTATION,
        probabilities={"seg": np.full((1, 2, 4, 4, 4), 0.5, dtype=np.float32)},
        continuous_maps={"cont": np.full((1, 1, 4, 4, 4), 3.0, dtype=np.float32)},
    )
    assert reduce_bundle_target(
        bundle, TargetSpec(output_name="cont", source="continuous_maps", reduction="sum")
    ) == pytest.approx(3.0 * 64.0)
    assert reduce_bundle_target(
        bundle,
        TargetSpec(
            output_name="seg",
            source="probabilities",
            class_index=1,
            reduction="voxel",
            voxel_index=(1, 1, 1),
        ),
    ) == pytest.approx(0.5)
    roi = np.zeros((4, 4, 4), dtype=np.bool_)
    roi[0:2, 0:2, 0:2] = True
    assert reduce_bundle_target(
        bundle,
        TargetSpec(
            output_name="cont",
            source="continuous_maps",
            roi_mask=roi,
            roi_source="ground_truth",
        ),
    ) == pytest.approx(3.0)
    with pytest.raises(InputError, match="out of bounds"):
        reduce_bundle_target(
            bundle, TargetSpec(output_name="seg", source="probabilities", class_index=5)
        )
    with pytest.raises(InputError, match="out of bounds"):
        reduce_bundle_target(
            bundle,
            TargetSpec(
                output_name="cont",
                source="continuous_maps",
                reduction="voxel",
                voxel_index=(9, 0, 0),
            ),
        )

    nn_base: type[Any] = nn.Module

    class _EdgeNet(nn_base):
        def __init__(self) -> None:
            super().__init__()
            self.feat = nn.Conv3d(1, 2, kernel_size=1)
            self.head = nn.Conv3d(2, 1, kernel_size=1)
            with torch.no_grad():
                self.feat.weight.fill_(1.0)
                self.feat.bias.zero_()
                self.head.weight.fill_(1.0)
                self.head.bias.zero_()

        def forward(self, x: Any) -> Any:
            return self.head(self.feat(x))

    adp = PyTorchModelAdapter(
        _EdgeNet(),
        name="edge_net",
        task=ModelTask.REGRESSION,
        output_name="pred",
        output_kind="continuous_maps",
    )
    vol = _synthetic_volume((6, 6, 6), fill=2.0)
    target = TargetSpec(output_name="pred", source="continuous_maps", reduction="mean")

    # Mean ablation preserves the spatial mean on a spatially uniform tensor
    mean_res = run_channel_ablation(adp, vol, "feat", target, channels=((0, 1),), mode="mean")
    assert mean_res.entries[0].channels == (0, 1)
    assert mean_res.entries[0].target_delta == pytest.approx(0.0, abs=1e-5)

    with pytest.raises(InputError, match="Unknown module"):
        run_channel_ablation(adp, vol, "missing", target)
    with pytest.raises(InputError, match="empty"):
        run_channel_ablation(adp, vol, "feat", target, channels=())
    with pytest.raises(InputError, match="out of range"):
        run_channel_ablation(adp, vol, "feat", target, channels=(9,))
    with pytest.raises(ContractViolationError, match="mode"):
        run_channel_ablation(adp, vol, "feat", target, mode="invalid")  # type: ignore[arg-type]

    # Exercise CKA spatial subsampling (216 > max_cka_samples=16) + degenerate constant CKA
    cmp = compare_model_adapters(adp, adp, vol, layers=("feat",), max_cka_samples=16)
    assert {f.code for f in cmp.findings} >= {
        "cka_spatial_subsampled",
        "cka_skipped_degenerate_layer",
    }
    assert cmp.layer_cka == {}

    # Mask comparison path without torch capabilities
    m1 = CallableModelAdapter(
        lambda a: a > 0.0,
        name="m1",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="masks",
    )
    m2 = CallableModelAdapter(
        lambda a: a > 10.0,
        name="m2",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="masks",
    )
    mask_cmp = compare_model_adapters(m1, m2, vol)
    assert mask_cmp.prediction_dice == pytest.approx(0.0)
    with pytest.raises(InputError, match="No matching output"):
        compare_model_adapters(m1, m2, vol, output_name="wrong")
