# Wrap nnU-Net v2 and MONAI Models

Integrate external 3D segmentation frameworks behind thin, prediction-only
PyNumbra adapters with explicit checkpoint SHA-256 provenance, path-traversal
protection, and fail-closed deserialization security gates.

```{note}
Full folder loading for nnU-Net v2 requires the optional `nnunetv2` package
(not installed in minimal environments). MONAI sliding-window inference and
bundle loading require the optional extra `pynumbra[monai]`. The examples
below demonstrate offline stubs and fail-closed security checks alongside live
`MonaiSlidingWindowAdapter` inference.
```

## 1. Wrap nnU-Net v2 (`NNUNetV2Adapter`)

Pass an injected duck-typed predictor for offline testing or wrapper
development. Note that the default mask output key is `"mask"` (for multi-class
predictions where `max_label > 1` or `len(class_names) > 2`, `predict()` also
emits per-class boolean masks in `bundle.masks` alongside the foreground union
mask at `masks[output_name]`, and populates `bundle.output_axes`). Because tiled
nnU-Net inference does not expose whole-volume activations or gradients,
`NNUNetV2Adapter` declares `PREDICT` (and `PROBABILITIES` when
`return_probabilities=True`) only.

```python
import tempfile

import numpy as np

from pynumbra.core import SpatialGeometry, SpatialImage
from pynumbra.errors import CapabilityError, ContractViolationError
from pynumbra.models import NNUNetV2Adapter

geom = SpatialGeometry(
    shape=(8, 16, 16),
    affine=np.diag([2.0, 1.0, 1.0, 1.0]),
    axes=("slice", "row", "column"),
    coordinate_system="LPS",
)
vol = np.zeros(geom.shape, dtype=np.float32)
vol[2:6, 4:12, 4:12] = 1.0
img = SpatialImage(array=vol, geometry=geom, intensity_unit="HU")


class _StubPredictor:
    def predict_single_npy_array(
        self,
        input_image: np.ndarray,
        image_properties: dict[str, object],
        segmentation_previous_stage: object = None,
        output_file_truncated: object = None,
        save_or_return_probabilities: bool = False,
    ) -> np.ndarray:
        return (input_image[0] > 0.5).astype(np.uint8)


nn_adapter = NNUNetV2Adapter(
    _StubPredictor(),
    name="nnunet_stub_demo",
    class_names=("background", "target"),
    checkpoint_sha256="a" * 64,
    folds=(0,),
)
nn_bundle = nn_adapter.predict(img)
print("nnU-Net stub mask voxels:", int(np.count_nonzero(nn_bundle.masks["mask"])))
print("nnU-Net caps:", sorted(c.value for c in nn_adapter.capabilities()))

try:
    nn_adapter.inspect(img, ["conv0"])
except CapabilityError as exc:
    print("nnU-Net inspect blocked:", type(exc).__name__)
```

Output:

```text
nnU-Net stub mask voxels: 256
nnU-Net caps: ['predict']
nnU-Net inspect blocked: CapabilityError
```

### Security Gates on `NNUNetV2Adapter.from_model_folder`

Loading a real nnU-Net v2 checkpoint folder uses `torch.load` with pickled
metadata. `from_model_folder` fails closed with `ContractViolationError`
unless `allow_unsafe_pickle=True` is passed explicitly, and rejects path
separators or traversal components in `checkpoint_name`:

```python
# Optional extra required for real folders: `nnunetv2` + `torch`
with tempfile.TemporaryDirectory() as tmp:
    try:
        NNUNetV2Adapter.from_model_folder(
            tmp,
            name="untrusted_nnunet",
            allow_unsafe_pickle=False,
        )
    except ContractViolationError as exc:
        print("pickle gate blocked:", type(exc).__name__)

    try:
        NNUNetV2Adapter.from_model_folder(
            tmp,
            name="traversal_nnunet",
            checkpoint_name="../escape.pth",
            allow_unsafe_pickle=True,
        )
    except ContractViolationError as exc:
        print("path traversal blocked:", type(exc).__name__)
```

Output:

```text
pickle gate blocked: ContractViolationError
path traversal blocked: ContractViolationError
```

When pointed at a verified local model folder with `nnunetv2` installed,
`from_model_folder` hashes all discovered checkpoint files into an aggregate
SHA-256 digest stored on `adapter.spec.checkpoint_sha256`, hashes contained
`plans.json`, `dataset.json`, and `dataset_fingerprint.json` configs into
`adapter.spec.metadata["config_sha256"]`, and rejects whitespace, path
separators, `..`, or ASCII control characters in string `folds` entries.

## 2. Run Tiled 3D Inference with `MonaiSlidingWindowAdapter`

Requires `pynumbra[monai]`. Because `sliding_window_inference` blends
overlapping tiles, `MonaiSlidingWindowAdapter` intentionally omits
`ACTIVATIONS` and `GRADIENTS` rather than fabricating whole-volume internals.
Both `MonaiSlidingWindowAdapter.predict` and `MonaiBundleAdapter.predict`
accept 3D `(S, R, C)`, 4D `(C, S, R, C)`, or 5D `(B, C, S, R, C)` inputs as well
as aligned multi-channel `Sequence[SpatialImage]` or `Mapping[str, SpatialImage]`
collections (shared with `NNUNetV2Adapter`, omitting per-channel
`SpatialImage.lineage` on collection inputs).

```python
import torch
import torch.nn as nn

from pynumbra.models import MonaiSlidingWindowAdapter

torch.manual_seed(0)
monai_net = nn.Conv3d(1, 2, kernel_size=3, padding=1).eval()
sw_adapter = MonaiSlidingWindowAdapter(
    monai_net,
    name="monai_sw_demo",
    roi_size=(4, 8, 8),
    sw_batch_size=2,
    overlap=0.25,
    mode="gaussian",
    output_name="logits",
    class_names=("background", "target"),
    apply_softmax=True,
)
sw_bundle = sw_adapter.predict(img)
print("MONAI SW logits shape:", sw_bundle.logits["logits"].shape)
print("MONAI SW caps:", sorted(c.value for c in sw_adapter.capabilities()))
```

Output:

```text
MONAI SW logits shape: (1, 2, 8, 16, 16)
MONAI SW caps: ['logits', 'predict', 'probabilities']
```

## 3. Load MONAI Bundles Safely (`load_monai_bundle_adapter`)

`load_monai_bundle_adapter` enforces three fail-closed security controls:

1. Scans config files for `_target_`, `$` (ConfigExpression), and `%` (external
   macros) and raises `ContractViolationError` unless `trust_bundle_code=True`.
2. Rejects `config_files` or `checkpoint_relpath` entries that traverse outside
   `bundle_dir` (`../`).
3. Loads PyTorch checkpoints with `weights_only=True` by default (rejecting empty
   `state_dict` payloads and non-callable `load_state_dict` targets); passing
   `allow_unsafe_pickle=True` is required to fall back to `weights_only=False`.
   Loader-owned `adapter_kwargs` keys (`name`, `task`, `device`,
   `checkpoint_sha256`) and metadata overwrites of adapter/loader-owned keys are
   rejected.

The snippet below verifies all gates offline using a `parser_factory` stub:

```python
import json
from pathlib import Path

from pynumbra.models import load_monai_bundle_adapter


class _StubParser:
    def __init__(self, config_files: list[str]) -> None:
        self.config_files = config_files

    def get_parsed_content(self, key: str) -> nn.Module:
        return nn.Conv3d(1, 2, kernel_size=1).eval()


with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    (root / "configs").mkdir()
    (root / "models").mkdir()
    (root / "configs" / "inference.json").write_text(
        json.dumps({"network_def": {"_target_": "torch.nn.Conv3d"}}),
        encoding="utf-8",
    )
    (root / "models" / "model.pt").write_bytes(b"synthetic-weights-placeholder")

    try:
        load_monai_bundle_adapter(
            root,
            name="bundle_untrusted",
            trust_bundle_code=False,
            parser_factory=_StubParser,
        )
    except ContractViolationError as exc:
        print("_target_ blocked:", type(exc).__name__)

    try:
        load_monai_bundle_adapter(
            root,
            name="bundle_traversal",
            config_files=("../escape.json",),
            trust_bundle_code=True,
            parser_factory=_StubParser,
        )
    except ContractViolationError as exc:
        print("bundle traversal blocked:", type(exc).__name__)

    bundle_adapter = load_monai_bundle_adapter(
        root,
        name="bundle_verified",
        trust_bundle_code=True,
        parser_factory=_StubParser,
    )
    print(
        "bundle loaded; checkpoint_sha256 len:",
        len(bundle_adapter.spec.checkpoint_sha256 or ""),
    )
    print("metadata keys:", sorted(bundle_adapter.spec.metadata.keys()))
```

Output:

```text
_target_ blocked: ContractViolationError
bundle traversal blocked: ContractViolationError
bundle loaded; checkpoint_sha256 len: 64
metadata keys: ['bundle_config_files', 'checkpoint_relpath', 'checkpoint_sha256', 'config_sha256', 'device', 'network_class', 'network_key', 'output_kind', 'trust_bundle_code', 'weights_loaded', 'weights_only']
```

## Common Pitfalls

- **Reading `masks["output"]` from `NNUNetV2Adapter`.** The default
  `output_name` is `"mask"`; pass `output_name=...` explicitly if you want a
  different key.
- **Enabling `allow_unsafe_pickle=True` or `trust_bundle_code=True` blindly.**
  Only opt in for locally verified checkpoints and bundle configs; both flags
  exist specifically to prevent arbitrary code execution on untrusted artifacts.
- **Passing relative traversal paths.** `checkpoint_name` in nnU-Net v2 must
  be a plain filename with no `/`, `\`, or `..`. Bundle paths must resolve
  strictly inside `bundle_dir`.
- **Expecting `GRADIENTS` from tiled wrappers.** Neither `NNUNetV2Adapter` nor
  `MonaiSlidingWindowAdapter` fabricates whole-volume activations or gradients.

## Related Documentation

- [Wrap PyTorch, Scikit-Learn, and Callable Models](wrap-pytorch-and-sklearn.md)
- {doc}`/_generated/notebooks/10_optional_sklearn_and_monai_adapters`
- [Audit Neural Internals and Faithfulness](audit-neural-internals.md)
