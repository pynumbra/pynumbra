# Wrap PyTorch, Scikit-Learn, and Callable Models

Wrap PyTorch modules, scikit-learn estimators, and plain Python callables
behind PyNumbra's uniform adapter contracts with truthful
`ModelCapability` negotiation, native prediction parity checks, and explicit
`CapabilityError` failures when an adapter cannot expose internals.

```{note}
For the rationale behind capability negotiation and faithful introspection, see
[Interpretability & Faithfulness](../../concepts/07-interpretability-faithfulness.md)
and [Model Contracts, Splits & Introspection](../../methods/model-contracts-and-introspection.md).
PyTorch and scikit-learn require the optional extras `pynumbra[torch]` and
`pynumbra[sklearn]`.
```

## 1. Wrap a PyTorch Module and Verify Native Parity

`PyTorchModelAdapter` exposes `predict`, `logits`, `probabilities`,
`activations`, and `gradients` when the underlying `torch.nn.Module` is
available. Use `PyTorchModelAdapter.from_state_dict(...)` (or
`load_torch_state_dict(...)`) when loading saved weights from disk so the
checkpoint SHA-256 digest is recorded on `adapter.spec`.

```python
import numpy as np
import torch
import torch.nn as nn

from pynumbra.core import CaseRef, SpatialGeometry, SpatialImage
from pynumbra.models import ModelCapability, ModelTask, PyTorchModelAdapter

torch.manual_seed(0)
net = nn.Sequential(
    nn.Conv3d(1, 4, kernel_size=3, padding=1),
    nn.ReLU(),
    nn.Conv3d(4, 2, kernel_size=1),
).eval()

torch_adapter = PyTorchModelAdapter(
    net,
    name="toy_cnn3d",
    task=ModelTask.SEGMENTATION,
    output_name="seg",
    output_kind="logits",
    class_names=("background", "foreground"),
    apply_softmax=True,
)

geom = SpatialGeometry(
    shape=(6, 8, 8),
    affine=np.diag([2.0, 1.0, 1.0, 1.0]),
    axes=("slice", "row", "column"),
    coordinate_system="LPS",
)
vol = np.linspace(-1.0, 1.0, num=6 * 8 * 8, dtype=np.float32).reshape(6, 8, 8)
img = SpatialImage(array=vol, geometry=geom, intensity_unit="HU")

bundle_pt = torch_adapter.predict(img, case_ref=CaseRef(case_id="CASE_001"))
with torch.no_grad():
    native_logits = net(torch.from_numpy(vol[None, None, ...])).numpy()
assert np.allclose(bundle_pt.logits["seg"], native_logits, atol=1e-5)

print("PyTorch parity OK; shape:", bundle_pt.logits["seg"].shape)
print("PyTorch caps:", sorted(c.value for c in torch_adapter.capabilities()))
print("Supports GRADIENTS?", torch_adapter.spec.supports(ModelCapability.GRADIENTS))
```

Output:

```text
PyTorch parity OK; shape: (1, 2, 6, 8, 8)
PyTorch caps: ['activations', 'gradients', 'logits', 'predict', 'probabilities']
Supports GRADIENTS? True
```

## 2. Wrap a Scikit-Learn Estimator for Tabular Cohorts

`ScikitLearnModelAdapter` accepts either a `FeatureTable` or a 2D NumPy array
in `.predict(...)`, and pairs directly with `MultimodalCase` via
`.predict_case(case, modality=...)`. No imaging input is required. If
`feature_names` is supplied alongside a fitted estimator that already defines
`feature_names_in_`, they must match exactly or `ContractViolationError` is
raised.

```python
from sklearn.linear_model import LogisticRegression

from pynumbra.core import FeatureTable, MultimodalCase
from pynumbra.models import ScikitLearnModelAdapter

rng = np.random.default_rng(0)
X_train = rng.normal(size=(40, 3))
y_train = (X_train[:, 0] - 0.5 * X_train[:, 1] > 0.0).astype(int)
clf = LogisticRegression().fit(X_train, y_train)

table = FeatureTable(
    modality="clinical",
    sample_ids=("S01", "S02", "S03"),
    patient_ids=("P01", "P02", "P03"),
    feature_names=("feat_a", "feat_b", "feat_c"),
    values=X_train[:3],
)
sk_adapter = ScikitLearnModelAdapter(
    clf,
    name="logreg_clinical",
    task=ModelTask.CLASSIFICATION,
    output_name="risk",
    feature_names=("feat_a", "feat_b", "feat_c"),
    class_names=("negative", "positive"),
)

bundle_sk = sk_adapter.predict(table)
assert np.allclose(bundle_sk.probabilities["risk"], clf.predict_proba(X_train[:3]), atol=1e-6)
print("Sklearn parity OK; probs shape:", bundle_sk.probabilities["risk"].shape)
print("Sklearn caps:", sorted(c.value for c in sk_adapter.capabilities()))

case = MultimodalCase(
    case=CaseRef(case_id="CASE_001"),
    expected_modalities=("clinical",),
    tables={"clinical": table.subset_samples(("S01",))},
)
bundle_case = sk_adapter.predict_case(case, modality="clinical")
print("Sklearn predict_case OK; shape:", bundle_case.probabilities["risk"].shape)
```

Output:

```text
Sklearn parity OK; probs shape: (3, 2)
Sklearn caps: ['logits', 'predict', 'probabilities']
Sklearn predict_case OK; shape: (1, 2)
```

## 3. Wrap a Plain Python Callable and Expect Truthful `CapabilityError`

Use `CallableModelAdapter` for black-box predictors or scripted baselines.
Calling `inspect(...)` or `input_gradient(...)` on adapters without
`ACTIVATIONS` or `GRADIENTS` fails loudly with `CapabilityError` instead of
fabricating internal signals.

```python
from pynumbra.errors import CapabilityError
from pynumbra.models import CallableModelAdapter, TargetSpec


def simple_threshold(x: np.ndarray) -> np.ndarray:
    return (x > 0.0).astype(np.float32)


cb_adapter = CallableModelAdapter(
    simple_threshold,
    name="threshold_baseline",
    task=ModelTask.SEGMENTATION,
    output_name="score",
    output_kind="probabilities",
    input_axes=("slice", "row", "column"),
)
bundle_cb = cb_adapter.predict(img)
print("Callable caps:", sorted(c.value for c in cb_adapter.capabilities()))
print("Callable output shape:", bundle_cb.probabilities["score"].shape)

target = TargetSpec(output_name="seg", source="logits", class_index=1, reduction="mean")
for adapter in (cb_adapter, sk_adapter):
    try:
        adapter.input_gradient(img, target)
    except CapabilityError as exc:
        print(f"CapabilityError ({adapter.spec.name}): {exc}")
```

Output:

```text
Callable caps: ['predict', 'probabilities']
Callable output shape: (6, 8, 8)
CapabilityError (threshold_baseline): Adapter 'callable' does not support required capability 'gradients'.
CapabilityError (logreg_clinical): Adapter 'sklearn' does not support required capability 'gradients'.
```

## Common Pitfalls

- **Wrong axis convention for `PyTorchModelAdapter`.** By default,
  `input_axes` is `("batch", "channel", "slice", "row", "column")`. Passing a
  3D `SpatialImage` automatically adds the singleton batch and channel axes,
  and passing an aligned `Sequence[SpatialImage]` or `Mapping[str, SpatialImage]`
  stacks channels into `(C, slice, row, column)` (omitting per-channel
  `SpatialImage.lineage`) before prepending the batch axis; raw arrays must
  match `input_axes`.
- **Omitting `output_axes` on custom 4D `PredictionBundle` outputs.** Built-in
  PyTorch, MONAI, and nnU-Net adapters populate `output_axes` automatically;
  custom `PredictionBundle` constructors emitting 4D arrays should specify
  `output_axes` (for example `{"probabilities": ("channel", "slice", "row", "column")}`)
  so `resolve_channel_axis` can disambiguate the channel dimension for target
  reductions and comparisons.
- **Conflicting `feature_names` on `ScikitLearnModelAdapter`.** When wrapping an
  estimator fitted on named columns (`estimator.feature_names_in_`), omit
  `feature_names` or pass the exact matching tuple in the same order.
- **Omitting `class_index` on multi-channel `TargetSpec`.** Multi-channel
  outputs require an explicit `class_index` before scalar reductions or
  gradients can be computed.
- **Assuming black-box adapters expose internals.** Always check
  `adapter.spec.supports(ModelCapability.GRADIENTS)` (or call
  `adapter.spec.require(...)`) before running gradient or activation analyses.
- **Skipping parity checks after wrapping.** Always compare
  `adapter.predict(...)` against native framework inference (`np.allclose`) to
  catch silent preprocessing or softmax/sigmoid mismatches.

## Related Documentation

- [Model Contracts, Splits & Introspection](../../methods/model-contracts-and-introspection.md)
- {doc}`/_generated/notebooks/05_model_contracts_splits_and_pytorch`
- {doc}`/_generated/notebooks/10_optional_sklearn_and_monai_adapters`
- [Wrap nnU-Net v2 and MONAI Models](wrap-nnunet-and-monai.md)
