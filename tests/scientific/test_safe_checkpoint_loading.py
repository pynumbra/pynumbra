# SPDX-License-Identifier: Apache-2.0
"""Scientific and security tests for safe weights_only=True PyTorch checkpoint loading."""

from __future__ import annotations

import importlib.util
import inspect
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pynumbra.artifacts.hashing import sha256_file
from pynumbra.errors import InputError, UnsupportedInputError
from pynumbra.models import ModelTask, PyTorchModelAdapter, load_torch_state_dict
from pynumbra.models import __all__ as models_all

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="Optional 'torch' extra is not installed.",
)


def _make_tiny_3d_seg_net() -> Any:
    pytest.importorskip("torch")
    nn = pytest.importorskip("torch.nn")

    class _TinySphereSeg3D(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv3d(1, 4, kernel_size=3, padding=1)
            self.act = nn.ReLU()
            self.head = nn.Conv3d(4, 1, kernel_size=1)

        def forward(self, x: Any) -> Any:
            return self.head(self.act(self.conv1(x)))

    return _TinySphereSeg3D()


def _synthetic_sphere_volume(
    shape: tuple[int, int, int] = (12, 16, 16),
) -> tuple[np.ndarray, np.ndarray]:
    zz, yy, xx = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    center = (shape[0] / 2.0, shape[1] / 2.0, shape[2] / 2.0)
    dist2 = (zz - center[0]) ** 2 + (yy - center[1]) ** 2 + (xx - center[2]) ** 2
    mask = dist2 <= 3.5**2
    image = np.full(shape, -100.0, dtype=np.float32)
    image[mask] = 150.0
    return image, mask


def test_load_torch_state_dict_exported_and_no_unsafe_flag() -> None:
    """load_torch_state_dict is exported and exposes no weights_only override parameter."""
    assert "load_torch_state_dict" in models_all
    sig_fn = inspect.signature(load_torch_state_dict)
    sig_cls = inspect.signature(PyTorchModelAdapter.from_state_dict)
    assert "weights_only" not in sig_fn.parameters
    assert "weights_only" not in sig_cls.parameters


def test_trained_3d_module_safe_checkpoint_roundtrip(tmp_path: Path) -> None:
    """A trained tiny 3D module saves/reloads via weights_only=True with exact SHA-256."""
    torch = pytest.importorskip("torch")
    f = pytest.importorskip("torch.nn.functional")

    torch.manual_seed(42)
    model = _make_tiny_3d_seg_net()
    image_np, mask_np = _synthetic_sphere_volume()

    x = torch.from_numpy(image_np[None, None, ...])
    y = torch.from_numpy(mask_np.astype(np.float32)[None, None, ...])

    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
    with torch.no_grad():
        initial_loss = float(f.binary_cross_entropy_with_logits(model(x), y).item())

    final_loss = initial_loss
    for _ in range(30):
        optimizer.zero_grad()
        loss = f.binary_cross_entropy_with_logits(model(x), y)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    assert final_loss < initial_loss * 0.25

    ckpt_path = tmp_path / "secret_dir_name" / "trained_tiny_seg.pt"
    ckpt_path.parent.mkdir(parents=True)
    torch.save(model.state_dict(), ckpt_path)
    expected_sha = sha256_file(ckpt_path)

    # Reload via helper
    fresh_a = _make_tiny_3d_seg_net()
    digest_a = load_torch_state_dict(fresh_a, ckpt_path, map_location="cpu", strict=True)
    assert digest_a == expected_sha

    for k, ref_tensor in model.state_dict().items():
        assert torch.equal(fresh_a.state_dict()[k], ref_tensor)

    # Reload via PyTorchModelAdapter.from_state_dict
    fresh_b = _make_tiny_3d_seg_net()
    adapter = PyTorchModelAdapter.from_state_dict(
        fresh_b,
        ckpt_path,
        name="trained_tiny_seg_3d",
        task=ModelTask.SEGMENTATION,
        output_name="output",
        output_kind="logits",
        apply_sigmoid=True,
    )
    assert adapter.spec.checkpoint_sha256 == expected_sha

    # Zero raw checkpoint path leakage in spec or metadata
    spec_text = str(adapter.spec.to_dict())
    assert str(tmp_path) not in spec_text
    assert "secret_dir_name" not in spec_text
    assert "trained_tiny_seg.pt" not in spec_text

    # Exact prediction parity with original trained model
    model.eval()
    with torch.no_grad():
        ref_prob = torch.sigmoid(model(x)).numpy()
    bundle = adapter.predict(image_np)
    assert "output" in bundle.probabilities
    assert np.allclose(bundle.probabilities["output"], ref_prob, atol=1e-6)
    pred_mask = bundle.probabilities["output"][0, 0] >= 0.5
    dice = (
        2.0
        * np.count_nonzero(pred_mask & mask_np)
        / (np.count_nonzero(pred_mask) + np.count_nonzero(mask_np))
    )
    assert dice > 0.95


def test_malicious_reduce_pickle_rejected_without_execution(tmp_path: Path) -> None:
    """Untrusted pickle payloads using __reduce__ fail loudly and NEVER execute code."""
    torch = pytest.importorskip("torch")

    marker = tmp_path / "pwned_marker.txt"

    class _ExploitPayload:
        def __reduce__(self) -> tuple[Any, tuple[str, ...]]:
            return (Path.write_text, (marker, "EXECUTED"))  # type: ignore[return-value]

    # 1. Raw pickle file (protocol 2 matches PyTorch's default serialization format)
    raw_pickle_path = tmp_path / "evil_raw.pkl"
    raw_pickle_path.write_bytes(pickle.dumps(_ExploitPayload(), protocol=2))

    model = _make_tiny_3d_seg_net()
    with pytest.raises(UnsupportedInputError, match="weights_only=True"):
        load_torch_state_dict(model, raw_pickle_path)
    assert not marker.exists(), "Arbitrary pickle __reduce__ code MUST NOT execute!"

    with pytest.raises(UnsupportedInputError, match="weights_only=True"):
        PyTorchModelAdapter.from_state_dict(
            model,
            raw_pickle_path,
            name="blocked_evil_raw",
            task=ModelTask.SEGMENTATION,
        )
    assert not marker.exists(), "Arbitrary pickle __reduce__ code MUST NOT execute!"

    # 2. torch.save()-wrapped malicious object (zip archive format)
    wrapped_path = tmp_path / "evil_wrapped.pt"
    torch.save(_ExploitPayload(), wrapped_path)
    with pytest.raises(UnsupportedInputError, match="weights_only=True"):
        load_torch_state_dict(model, wrapped_path)
    assert not marker.exists(), "Arbitrary torch.save __reduce__ code MUST NOT execute!"


def test_invalid_checkpoint_payloads_and_paths_fail_loudly(tmp_path: Path) -> None:
    """Missing files, non-modules, corrupt bytes, non-tensor dicts, and mismatches fail loudly."""
    torch = pytest.importorskip("torch")

    model = _make_tiny_3d_seg_net()

    # Non-nn.Module
    valid_path = tmp_path / "valid.pt"
    torch.save(model.state_dict(), valid_path)
    with pytest.raises(InputError, match=r"torch\.nn\.Module"):
        load_torch_state_dict(object(), valid_path)

    # Missing file and directory path
    with pytest.raises(InputError, match="does not exist or is not a regular file"):
        load_torch_state_dict(model, tmp_path / "missing.pt")
    with pytest.raises(InputError, match="does not exist or is not a regular file"):
        load_torch_state_dict(model, tmp_path)

    # Corrupt bytes
    corrupt_path = tmp_path / "corrupt.pt"
    corrupt_path.write_bytes(b"not a valid torch checkpoint")
    with pytest.raises(UnsupportedInputError, match="weights_only=True"):
        load_torch_state_dict(model, corrupt_path)

    # Non-mapping payload (list of tensors)
    list_path = tmp_path / "list.pt"
    torch.save([torch.zeros(2, 2)], list_path)
    with pytest.raises(UnsupportedInputError, match="mapping"):
        load_torch_state_dict(model, list_path)

    # Empty state_dict
    empty_path = tmp_path / "empty.pt"
    torch.save({}, empty_path)
    with pytest.raises(UnsupportedInputError, match="empty"):
        load_torch_state_dict(model, empty_path)

    # Non-string key
    bad_key_path = tmp_path / "bad_key.pt"
    torch.save({0: torch.zeros(1)}, bad_key_path)
    with pytest.raises(UnsupportedInputError, match="non-empty strings"):
        load_torch_state_dict(model, bad_key_path)

    # Non-tensor value
    bad_val_path = tmp_path / "bad_val.pt"
    torch.save({"conv1.weight": "not_a_tensor"}, bad_val_path)
    with pytest.raises(UnsupportedInputError, match=r"torch\.Tensor"):
        load_torch_state_dict(model, bad_val_path)

    # Incompatible state_dict with strict=True
    wrong_shape_path = tmp_path / "wrong_shape.pt"
    torch.save({"conv1.weight": torch.zeros(1, 1, 1, 1, 1)}, wrong_shape_path)
    with pytest.raises(InputError, match="incompatible"):
        load_torch_state_dict(model, wrong_shape_path, strict=True)

    # Corrupt ZIP-embedded truncated pickle (CA-004: must not leak struct.error)
    import zipfile

    bad_zip_path = tmp_path / "secret_bad_zip_name.pt"
    with zipfile.ZipFile(bad_zip_path, "w") as zf:
        zf.writestr("archive/data.pkl", b"\x80\x02X\x01\x00\x00")
        zf.writestr("archive/version", b"3\n")
    with pytest.raises(UnsupportedInputError, match="weights_only=True") as exc_info:
        load_torch_state_dict(model, bad_zip_path)
    assert "secret_bad_zip_name.pt" not in str(exc_info.value)

    # Invalid constructor args must fail BEFORE mutating module weights (CA-006)
    from pynumbra.errors import ContractViolationError

    target_mod = _make_tiny_3d_seg_net()
    before_weights = {k: v.detach().clone() for k, v in target_mod.state_dict().items()}
    with pytest.raises(ContractViolationError, match="output_kind"):
        PyTorchModelAdapter.from_state_dict(
            target_mod,
            valid_path,
            name="bad_ctor",
            task=ModelTask.SEGMENTATION,
            output_kind="not_valid",  # type: ignore[arg-type]
        )
    for k, orig in before_weights.items():
        assert torch.equal(target_mod.state_dict()[k], orig)
