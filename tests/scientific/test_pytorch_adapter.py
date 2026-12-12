# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage
from pynumbra.errors import CapabilityError, InputError
from pynumbra.models import ModelCapability, ModelTask, PyTorchModelAdapter, TargetSpec

torch = pytest.importorskip("torch")
nn = torch.nn
functional = torch.nn.functional


class _MiniUNet3D(nn.Module):
    def __init__(self, *, raise_in_forward: bool = False) -> None:
        super().__init__()
        self.raise_in_forward = raise_in_forward
        self.enc = nn.Conv3d(1, 2, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.dec = nn.Conv3d(2, 2, kernel_size=1)
        self.unused_branch = nn.Conv3d(2, 2, kernel_size=1)

    def forward(self, x: Any) -> Any:
        h = self.act(self.enc(x))
        if self.raise_in_forward:
            raise RuntimeError("Intentional forward failure to verify hook cleanup")
        return self.dec(h)


class _ReusedBlockNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared_conv = nn.Conv3d(1, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.shared_conv.weight.fill_(2.0)

    def forward(self, x: Any) -> Any:
        return self.shared_conv(self.shared_conv(x))


class _QuadraticModule(nn.Module):
    def __init__(self, weights: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("weights", torch.tensor(weights, dtype=torch.float32))

    def forward(self, x: Any) -> Any:
        return self.weights * (x * x)


def _synthetic_spatial_ct(shape: tuple[int, int, int] = (4, 5, 6)) -> SpatialImage:
    rng = np.random.default_rng(123)
    arr = rng.normal(loc=0.0, scale=1.0, size=shape).astype(np.float32)
    geom = SpatialGeometry(shape=shape, affine=np.eye(4, dtype=np.float64))
    return SpatialImage(array=arr, geometry=geom, intensity_unit="HU")


def test_pytorch_adapter_native_forward_parity_and_probabilities() -> None:
    torch.manual_seed(0)
    net = _MiniUNet3D()
    net.train()  # Confirm predict() switches to eval() and restores train() cleanly

    ct = _synthetic_spatial_ct((4, 5, 6))
    adapter = PyTorchModelAdapter(
        net,
        name="mini_unet_3d",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="logits",
        class_names=("background", "target"),
        apply_softmax=True,
    )
    assert adapter.capabilities() == frozenset(
        {
            ModelCapability.PREDICT,
            ModelCapability.LOGITS,
            ModelCapability.PROBABILITIES,
            ModelCapability.ACTIVATIONS,
            ModelCapability.GRADIENTS,
        }
    )

    bundle = adapter.predict(ct, case_ref=CaseRef(case_id="case_01"))
    assert net.training is True
    assert bundle.geometry == ct.geometry
    assert bundle.case_ref == CaseRef(case_id="case_01")

    with torch.no_grad():
        net.eval()
        x = torch.from_numpy(ct.array[np.newaxis, np.newaxis, ...].copy())
        expected_logits = net(x).numpy()
        expected_probs = torch.softmax(torch.from_numpy(expected_logits), dim=1).numpy()

    np.testing.assert_allclose(bundle.logits["seg"], expected_logits, atol=1e-6)
    np.testing.assert_allclose(bundle.probabilities["seg"], expected_probs, atol=1e-6)
    assert np.all((bundle.probabilities["seg"] >= 0.0) & (bundle.probabilities["seg"] <= 1.0))


def test_linear_conv3d_closed_form_analytical_gradients() -> None:
    conv = nn.Conv3d(1, 2, kernel_size=3, padding=1, bias=False)
    with torch.no_grad():
        conv.weight[0, 0].fill_(0.25)
        conv.weight[1, 0, :, :, :].zero_()
        conv.weight[1, 0, 1, 1, 1] = 3.0
        conv.weight[1, 0, 0, 1, 1] = -1.5

    ct = _synthetic_spatial_ct((4, 5, 6))
    adapter = PyTorchModelAdapter(
        conv,
        name="linear_conv3d",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="logits",
    )

    roi_mask = np.zeros((4, 5, 6), dtype=bool)
    roi_mask[1:3, 2:4, 1:5] = True

    for reduction, voxel_idx, mask_arg, roi_src in (
        ("sum", None, None, "full_volume"),
        ("mean", None, None, "full_volume"),
        ("voxel", (2, 3, 4), None, "full_volume"),
        ("sum", None, roi_mask, "ground_truth"),
        ("mean", None, roi_mask, "ground_truth"),
    ):
        target = TargetSpec(
            output_name="seg",
            source="logits",
            class_index=1,
            reduction=reduction,  # type: ignore[arg-type]
            voxel_index=voxel_idx,
            roi_mask=mask_arg,
            roi_source=roi_src,  # type: ignore[arg-type]
        )
        res = adapter.input_gradient(ct, target)
        assert res.input_gradient.shape == ct.array.shape

        # Independent closed-form gradient of a linear Conv3d:
        # d(<dY, Y>) / dX = ConvTranspose3d(dY, W)
        grad_out = torch.zeros((1, 2, 4, 5, 6), dtype=torch.float32)
        if reduction == "voxel":
            assert voxel_idx is not None
            grad_out[0, 1, voxel_idx[0], voxel_idx[1], voxel_idx[2]] = 1.0
        elif mask_arg is not None:
            m_t = torch.from_numpy(mask_arg)
            val = 1.0 if reduction == "sum" else 1.0 / float(np.count_nonzero(mask_arg))
            grad_out[0, 1, m_t] = val
        else:
            val = 1.0 if reduction == "sum" else 1.0 / float(np.prod(ct.array.shape))
            grad_out[0, 1].fill_(val)

        expected_dx = (
            functional.conv_transpose3d(grad_out, conv.weight, padding=1)[0, 0].detach().numpy()
        )
        np.testing.assert_allclose(res.input_gradient, expected_dx, atol=1e-5)

    # Crucially, model parameter .grad must remain completely untouched
    assert all(p.grad is None for p in conv.parameters())


def test_quadratic_module_input_dependent_analytical_gradient() -> None:
    shape = (3, 4, 5)
    weights = np.arange(1, 1 + int(np.prod(shape)), dtype=np.float32).reshape(1, 1, *shape) * 0.1
    mod = _QuadraticModule(weights)
    adapter = PyTorchModelAdapter(
        mod,
        name="quadratic_net",
        task=ModelTask.REGRESSION,
        output_name="pred",
        output_kind="continuous_maps",
    )
    ct = _synthetic_spatial_ct(shape)
    target = TargetSpec(output_name="pred", source="continuous_maps", reduction="sum")
    res = adapter.input_gradient(ct, target)
    expected = 2.0 * weights[0, 0] * ct.array
    np.testing.assert_allclose(res.input_gradient, expected, atol=1e-5)


def test_hooks_removed_baseline_invariant_reused_layers_and_memory_budget() -> None:
    torch.manual_seed(1)
    net = _MiniUNet3D()
    ct = _synthetic_spatial_ct((4, 5, 6))
    adapter = PyTorchModelAdapter(net, name="mini_unet_3d", task=ModelTask.SEGMENTATION)

    baseline = adapter.predict(ct)
    insp = adapter.inspect(
        ct,
        ["enc", "act", "unused_branch"],
        retain_arrays=False,
    )
    # Inspect never perturbs forward outputs
    np.testing.assert_array_equal(insp.prediction.logits["output"], baseline.logits["output"])
    assert insp.total_retained_nbytes == 0
    assert insp.total_captured_nbytes > 0
    assert any(f.code == "layer_not_executed" for f in insp.warnings)
    assert all(len(m._forward_hooks) == 0 for m in net.modules())

    # Tight budget retains small layer or triggers budget warning cleanly
    insp_budget = adapter.inspect(ct, ["enc", "dec"], retain_arrays=True, max_retained_bytes=16)
    assert insp_budget.total_retained_nbytes == 0
    assert any(f.code == "activation_budget_exceeded" for f in insp_budget.warnings)

    # Full budget actually retains read-only activation arrays
    insp_full = adapter.inspect(ct, ["enc"], retain_arrays=True, max_retained_bytes=1024 * 1024)
    assert insp_full.activations[0].array is not None
    assert not insp_full.activations[0].array.flags.writeable
    assert insp_full.total_retained_nbytes == insp_full.activations[0].array.nbytes

    # Exception mid-forward still removes all hooks and restores training state
    failing_net = _MiniUNet3D(raise_in_forward=True)
    failing_net.train()
    failing_adapter = PyTorchModelAdapter(
        failing_net, name="failing_net", task=ModelTask.SEGMENTATION
    )
    with pytest.raises(RuntimeError, match="Intentional forward failure"):
        failing_adapter.inspect(ct, ["enc", "act"])
    assert failing_net.training is True
    assert all(len(m._forward_hooks) == 0 for m in failing_net.modules())

    # Reused module distinguishes call_index=0 and call_index=1
    reused = _ReusedBlockNet()
    reused_adapter = PyTorchModelAdapter(reused, name="reused", task=ModelTask.SEGMENTATION)
    insp_reused = reused_adapter.inspect(ct, ["shared_conv"])
    assert [a.call_index for a in insp_reused.activations] == [0, 1]
    assert insp_reused.activations[0].layer_name == "shared_conv"
    assert insp_reused.activations[1].layer_name == "shared_conv"

    # Dead ReLU unit verification: negative input yields zero_fraction == 1.0
    neg_ct = SpatialImage(
        array=np.full((4, 5, 6), -5.0, dtype=np.float32),
        geometry=ct.geometry,
        intensity_unit="HU",
    )
    dead_mod = nn.Sequential(nn.Identity(), nn.ReLU())
    dead_adapter = PyTorchModelAdapter(dead_mod, name="dead_relu", task=ModelTask.REGRESSION)
    dead_insp = dead_adapter.inspect(neg_ct, ["1"])
    assert dead_insp.activations[0].zero_fraction == pytest.approx(1.0)


def test_pytorch_adapter_error_paths() -> None:
    net = _MiniUNet3D()
    ct = _synthetic_spatial_ct((4, 5, 6))
    adapter = PyTorchModelAdapter(net, name="mini", task=ModelTask.SEGMENTATION)

    with pytest.raises(InputError, match="Unknown PyTorch layer"):
        adapter.inspect(ct, ["does_not_exist"])

    # Probabilities target without apply_softmax/apply_sigmoid raises CapabilityError
    with pytest.raises(CapabilityError, match="probabilities"):
        adapter.input_gradient(
            ct,
            TargetSpec(output_name="output", source="probabilities", class_index=1),
        )

    # Multi-channel target without class_index fails explicitly
    with pytest.raises(InputError, match=r"TargetSpec\.class_index"):
        adapter.input_gradient(ct, TargetSpec(output_name="output", source="logits"))

    # Out-of-bounds class_index / voxel_index rejected
    with pytest.raises(InputError, match="out of bounds"):
        adapter.input_gradient(
            ct, TargetSpec(output_name="output", source="logits", class_index=99)
        )
    with pytest.raises(InputError, match="out of bounds"):
        adapter.input_gradient(
            ct,
            TargetSpec(
                output_name="output",
                source="logits",
                class_index=0,
                reduction="voxel",
                voxel_index=(99, 0, 0),
            ),
        )
    with pytest.raises(InputError, match="Unknown target output_name"):
        adapter.input_gradient(ct, TargetSpec(output_name="missing_head", class_index=0))
    with pytest.raises(InputError, match="does not match"):
        adapter.input_gradient(
            ct,
            TargetSpec(output_name="output", source="continuous_maps", class_index=0),
        )
    bad_roi = np.ones((2, 2, 2), dtype=bool)
    with pytest.raises(InputError, match="does not match spatial output shape"):
        adapter.input_gradient(
            ct,
            TargetSpec(
                output_name="output",
                source="logits",
                class_index=0,
                roi_mask=bad_roi,
                roi_source="ground_truth",
            ),
        )
    with pytest.raises(InputError, match="at least one layer"):
        adapter.inspect(ct, [])
    with pytest.raises(InputError, match=r"torch\.nn\.Module"):
        PyTorchModelAdapter("not_a_module", name="bad", task=ModelTask.SEGMENTATION)


class _TupleAndDictNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv3d(1, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.conv.weight.fill_(1.0)
        self.tuple_block = _TupleBlock()
        self.non_tensor_block = _NonTensorBlock()

    def forward(self, x: Any) -> dict[str, Any]:
        t, _aux = self.tuple_block(self.conv(x))
        _ = self.non_tensor_block(t)
        return {"seg": t}


class _TupleBlock(nn.Module):
    def forward(self, x: Any) -> tuple[Any, Any]:
        return (x, x * 2.0)


class _NonTensorBlock(nn.Module):
    def forward(self, x: Any) -> dict[str, int]:
        return {"count": int(x.numel())}


def test_pytorch_sigmoid_preprocess_dict_output_and_tuple_hooks() -> None:
    ct = _synthetic_spatial_ct((3, 4, 5))
    net = _TupleAndDictNet().double()
    adapter = PyTorchModelAdapter(
        net,
        name="tuple_dict_net",
        task=ModelTask.SEGMENTATION,
        output_name="seg",
        output_kind="logits",
        apply_sigmoid=True,
        dtype="float64",
        preprocess=lambda arr: np.clip(arr, -2.0, 2.0),
    )
    assert "conv" in adapter.list_layers()

    # 4D input (C=1, S, R, C) expands cleanly
    pred_4d = adapter.predict(ct.array[np.newaxis, ...])
    probs = pred_4d.probabilities["seg"]
    assert probs.shape == (1, 1, 3, 4, 5)
    assert np.all((probs > 0.0) & (probs < 1.0))

    # Tuple output & non-tensor output hooks emit warnings without failing
    insp = adapter.inspect(ct, ["tuple_block", "non_tensor_block"])
    codes = {f.code for f in insp.warnings}
    assert "tuple_activation_output" in codes
    assert "non_tensor_activation" in codes

    # Probabilities target gradient with apply_sigmoid=True matches d(sigmoid(x))/dx
    grad_prob = adapter.input_gradient(
        ct,
        TargetSpec(output_name="seg", source="probabilities", class_index=0, reduction="sum"),
    )
    clipped = np.clip(ct.array, -2.0, 2.0)
    sig = 1.0 / (1.0 + np.exp(-clipped))
    expected_grad = sig * (1.0 - sig)
    np.testing.assert_allclose(grad_prob.input_gradient, expected_grad, atol=1e-5)

    # output_kind='probabilities' forbids source='logits'
    prob_net = nn.Sequential(nn.Conv3d(1, 1, kernel_size=1), nn.Sigmoid())
    prob_adapter = PyTorchModelAdapter(
        prob_net,
        name="direct_prob",
        task=ModelTask.SEGMENTATION,
        output_kind="probabilities",
    )
    with pytest.raises(CapabilityError, match="logits"):
        prob_adapter.input_gradient(ct, TargetSpec(output_name="output", source="logits"))
