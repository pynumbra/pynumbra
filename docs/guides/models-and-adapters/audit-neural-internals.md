# Audit Neural Internals and Faithfulness

Trace the executed computation graph, flag dead or saturated channels, run
causal channel ablation with matched random controls, compute Integrated
Gradients with signed-vs-unsigned weight-randomization sanity checks, and
measure representation similarity with debiased linear CKA.

```{note}
For the theory behind Integrated Gradients completeness, signed vs. unsigned
Adebayo randomization checks, and debiased CKA, see
[Interpretability & Faithfulness](../../concepts/07-interpretability-faithfulness.md).
Requires `pynumbra[torch]`.
```

## 1. Set Up a Trained Model and Weight-Randomized Control

```python
import copy

import numpy as np
import torch
import torch.nn as nn

from pynumbra.analysis import (
    compare_attribution_randomization,
    diagnose_layer_channels,
    integrated_gradients,
    linear_cka,
    run_channel_ablation,
)
from pynumbra.core import SpatialGeometry, SpatialImage
from pynumbra.models import ModelTask, PyTorchModelAdapter, TargetSpec, trace_executed_graph


class _MiniCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv3d(1, 4, kernel_size=3, padding=1)
        self.act = nn.ReLU()
        self.conv2 = nn.Conv3d(4, 2, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.act(self.conv1(x)))


torch.manual_seed(11)
trained = _MiniCNN().eval()
with torch.no_grad():
    trained.conv1.weight[0].zero_()
    trained.conv1.bias[0] = -5.0  # Force channel 0 dead

randomized = copy.deepcopy(trained).eval()
torch.manual_seed(99)
with torch.no_grad():
    for p in randomized.parameters():
        p.copy_(torch.randn_like(p) * 0.5)

geom = SpatialGeometry(
    shape=(6, 8, 8),
    affine=np.diag([2.0, 1.0, 1.0, 1.0]),
    axes=("slice", "row", "column"),
    coordinate_system="LPS",
)
rng = np.random.default_rng(3)
arr = rng.normal(0.0, 1.0, size=geom.shape).astype(np.float32)
img = SpatialImage(array=arr, geometry=geom, intensity_unit="HU")

adapter = PyTorchModelAdapter(
    trained,
    name="mini_cnn_trained",
    task=ModelTask.SEGMENTATION,
    output_name="seg",
    output_kind="logits",
)
rand_adapter = PyTorchModelAdapter(
    randomized,
    name="mini_cnn_random",
    task=ModelTask.SEGMENTATION,
    output_name="seg",
    output_kind="logits",
)
target = TargetSpec(output_name="seg", source="logits", class_index=1, reduction="mean")
```

## 2. Trace the Executed Graph

`trace_executed_graph` combines runtime forward hooks with optional FX tracing
to record executed nodes, tensor edges, reused modules, and unexecuted branches.
Call `graph.to_mermaid()` to render a diagram in documentation or reports.

```python
graph = trace_executed_graph(adapter, img, include_containers=False, attempt_fx=True)
print("trace_method:", graph.trace_method, "fx_traceable:", graph.fx_traceable)
print("nodes:", [(n.module_name, n.module_type) for n in graph.nodes])
print("findings:", [f.code for f in graph.findings])
```

Output:

```text
trace_method: runtime_hooks+fx fx_traceable: True
nodes: [('conv1', 'Conv3d'), ('act', 'ReLU'), ('conv2', 'Conv3d')]
findings: []
```

## 3. Diagnose Dead/Saturated Channels and Run Causal Ablation

`diagnose_layer_channels` inspects per-channel activation statistics;
`run_channel_ablation` zeroes (or replaces) selected channels and compares the
target delta against size-matched random channel controls.

```python
chan_report = diagnose_layer_channels(adapter, img, layers=("act",))
print("dead channels in act:", chan_report.layers[0].dead_channel_indices)
print("channel diag findings:", [f.code for f in chan_report.findings])

ablation = run_channel_ablation(
    adapter,
    img,
    layer_name="act",
    target=target,
    channels=(0, 1, 2, 3),
    mode="zero",
    matched_random_controls=2,
    seed=0,
)
for entry in ablation.entries:
    print(
        f"ch={entry.channels}: delta={entry.target_delta:+.5f}, "
        f"vs_ctrl={entry.delta_vs_control:+.5f}"
    )
print("ablation findings:", [f.code for f in ablation.findings])
```

Output:

```text
dead channels in act: (0,)
channel diag findings: ['dead_channels_detected']
ch=(0,): delta=+0.00000, vs_ctrl=-0.00301
ch=(1,): delta=-0.06959, vs_ctrl=-0.07122
ch=(2,): delta=+0.00026, vs_ctrl=+0.00026
ch=(3,): delta=+0.00301, vs_ctrl=+0.00288
ablation findings: ['channel_ablation_single_case']
```

## 4. Run Integrated Gradients and Randomization Sanity Checks

Compute Integrated Gradients on both the trained model and its randomized
control, then pass `result.spatial_map` to `compare_attribution_randomization`.
Passing `input_array` also screens for unsigned magnitude (`|IG|`) input
artifacts. `integrated_gradients` (and `run_occlusion_intervention` with
scalar or per-channel `fill_value`) also accepts aligned multi-channel
`Sequence[SpatialImage]` or `Mapping[str, SpatialImage]` collections.

```python
ig_trained = integrated_gradients(adapter, img, target, steps=24)
ig_rand = integrated_gradients(rand_adapter, img, target, steps=24)
print(
    "IG completeness delta:",
    round(ig_trained.metrics["convergence_delta"], 5),
    "findings:",
    [f.code for f in ig_trained.warnings],
)

assert ig_trained.spatial_map is not None and ig_rand.spatial_map is not None
sanity = compare_attribution_randomization(
    ig_trained.spatial_map,
    ig_rand.spatial_map,
    input_array=arr,
    baseline=0.0,
    control_name="full_model_randomization",
)
print(
    f"signed_rho={sanity.signed_spearman_rho:.3f}, "
    f"unsigned_rho={sanity.unsigned_spearman_rho:.3f}, "
    f"passed_signed={sanity.passed_signed_check}, "
    f"unsigned_artifact={sanity.unsigned_input_artifact_detected}"
)
print("sanity findings:", [f.code for f in sanity.findings])
```

Output:

```text
IG completeness delta: 5e-05 findings: []
signed_rho=0.431, unsigned_rho=0.608, passed_signed=False, unsigned_artifact=False
sanity findings: ['signed_attribution_randomization_failure']
```

## 5. Compare Representation Geometry with Debiased Linear CKA

`linear_cka(x, y, debiased=True)` operates on 2D `(n_samples, n_features)`
representation matrices and corrects finite-sample HSIC bias.

```python
X = rng.normal(size=(24, 16))
Y = X @ rng.normal(size=(16, 12)) + 0.1 * rng.normal(size=(24, 12))
cka = linear_cka(X, Y, debiased=True)
print(f"debiased linear_cka={cka.score:.3f} (n={cka.n_samples}, dims={cka.dim_x}x{cka.dim_y})")
```

Output:

```text
debiased linear_cka=0.677 (n=24, dims=16x12)
```

## Common Pitfalls

- **Evaluating only unsigned `|IG|` maps.** Absolute magnitudes can preserve
  input edge/intensity structure even after weight randomization; always check
  `passed_signed_check` and `unsigned_input_artifact_detected`.
- **Over-interpreting single-case channel ablation.** `run_channel_ablation`
  always emits `channel_ablation_single_case` as a reminder to aggregate
  across a cohort before claiming causal specialization.
- **Using `ig_result.arrays` instead of `ig_result.spatial_map`.**
  `AnalysisResult` exposes the attribution tensor via `.spatial_map` and scalar
  diagnostics (such as `convergence_delta`) via `.metrics`.
- **Omitting `debiased=True` on small batches.** Biased CKA inflates
  similarity when `n_samples` is small relative to `n_features`.

## Related Documentation

- [Interpretability & Faithfulness](../../concepts/07-interpretability-faithfulness.md)
- [Executed Graph, Channel Ablation & Studio](../../methods/executed-graph-channel-ablation-and-studio.md)
- [Attribution, Interventions & Uncertainty](../../methods/attribution-interventions-and-uncertainty.md)
- {doc}`/_generated/notebooks/13_executed_graph_channel_ablation_and_studio`
