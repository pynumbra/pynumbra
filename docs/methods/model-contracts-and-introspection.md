# Scientific Method Card: Patient-Grouped Splits, Model Contracts, and Introspection

## 1. Purpose & Scope

Establish mathematically consistent, framework-agnostic contracts for:

1. **Leakage-free patient-grouped, K-fold, leave-site-out, and nested dataset splitting** (`pynumbra.core.splits`).
2. **Explicit model capability negotiation and typed outputs** (`pynumbra.models.contracts`).
3. **Deterministic forward inference, selective forward-hook activation capture, and target-specific input gradients** (`pynumbra.models.callable`, `pynumbra.models.pytorch`).
4. **Safe thin external segmentation adapters** (`NNUNetV2Adapter`, `MonaiBundleAdapter`, `load_monai_bundle_adapter` in `pynumbra.models.nnunet` and `pynumbra.models.monai`).

All methods are designed for research evaluation on 3D biomedical imaging volumes and tabular/scalar outputs. Non-differentiable postprocessing (e.g., `argmax`, connected-component filtering, hard thresholding) sits outside the differentiable target path.

## 2. Algorithm & Equations

### Patient-Grouped Splitting (`group_split_cases`)

Given a sequence of pseudonymous `CaseRecord(case_id, patient_id, label)` entries:

1. Sort `patient_id` values canonically before permutation so input row shuffling never changes the split for a fixed `seed`.
2. Allocate split counts `(n_train, n_val, n_test)` via largest-remainder rounding over `(train_fraction, val_fraction, test_fraction)` summing to `1.0`, guaranteeing exact zero allocation for zero fractions.
3. Assign all cases sharing a `patient_id` atomically to one split (`SplitAssignment` rejects any `patient_id` overlap across splits or duplicate `case_id` via `ContractViolationError`).
4. When `stratify=True`, group patients by `(type(label).__name__, str(label))` after verifying every patient has a single unique non-`None` label.

### Multi-Site Grouped & Nested CV Splits (`group_kfold_cases`, `leave_site_out_splits`, `nested_splits`)

- `group_kfold_cases(cases, *, n_splits=5, seed=0)` builds deterministic patient-grouped K-fold `CrossValidationPlan` / `CrossValidationFold` splits with zero patient overlap between train and test in every fold and an exact partition of all cases across test folds.
- `leave_site_out_splits(cases, ...)` requires a non-empty `CaseRecord.site_id` on every record (`MissingMetadataError` otherwise) and rejects any cross-site patient leakage with `ContractViolationError`, yielding one fold per held-out site for strictly out-of-sample site generalization checks.
- `nested_splits(cases, *, outer_strategy="leave_site_out", n_outer_splits=5, n_inner_splits=5, stratify=False, patient_stratify_labels=None, seed=0)` returns a `NestedSplitPlan` of `NestedSplitFold` entries pairing either `"leave_site_out"` or `"group_kfold"` outer folds with inner patient-grouped K-fold `CrossValidationPlan`s constructed strictly over `outer_train` using order-independent `sha256(f"{seed}:{outer_fold.fold_id}")` inner seeds. `NestedSplitFold` and `NestedSplitPlan` enforce exact `outer_train` case containment, zero outer/inner patient overlap with `outer_test`, validated split counts (`>= 2`), deterministic `.digest()`, and raw-patient-ID-free `.to_dict()` serialization.

### External Segmentation Adapters (`NNUNetV2Adapter`, `MonaiBundleAdapter`)

- `NNUNetV2Adapter` wraps an injected nnU-Net v2 predictor (`predict_single_npy_array`), or opt-in `from_model_folder(..., allow_unsafe_pickle=True)` for checkpoint loading (rejecting whitespace, path separators, traversal, and ASCII control characters in string fold specs while hashing contained `plans.json`, `dataset.json`, and `dataset_fingerprint.json` into `metadata["config_sha256"]`), records `checkpoint_sha256`, and declares prediction-only capabilities (`supports_gradients=False`, `supports_activations=False`). For multi-class predictions (`max_label > 1` or `len(class_names) > 2`), `predict()` rejects negative integer labels (`InputError`) and populates per-class boolean masks in `bundle.masks` alongside the foreground union mask at `masks[output_name]`.
- `MonaiBundleAdapter` (also exported as `MonaiModelAdapter`) wraps an injected network; `load_monai_bundle_adapter` scans bundle configs before parsing for `_target_` keys and MONAI `$`/`%` expressions, refuses them unless `trust_bundle_code=True`, enforces strict path containment inside `bundle_dir`, rejects loader-owned keys (`name`, `task`, `device`, `checkpoint_sha256`) in `adapter_kwargs`, validates a callable `load_state_dict` and non-empty `state_dict`, hashes configs/checkpoints, protects loader/adapter-owned `metadata` keys from caller overwrite, and loads PyTorch weights with `weights_only=True` unless `allow_unsafe_pickle=True` is explicitly passed. Offline tests inject `parser_factory` so no weights are deserialized through Torch.

### Probability Bounds vs. Raw Logits (`PredictionBundle`)

`PredictionBundle` isolates unnormalized `logits` from `[0, 1]`-bounded `probabilities`, boolean `masks`, and `continuous_maps`. Every array placed in `probabilities` is verified finite and within `[-1e-6, 1.0 + 1e-6]`, preventing silent differentiation or evaluation of raw logits under probability semantics. Optional `output_axes: Mapping[str, tuple[str, ...]]` (serialized in `to_summary_dict()`) records explicit per-output axis semantics so downstream consumers (`resolve_channel_axis` in `pynumbra.analysis.channels`, `reduce_bundle_target`, `compare_model_adapters`, and `run_occlusion_intervention`) disambiguate channel axes rather than guessing 4D layouts. Adapters (`CallableModelAdapter`, `PyTorchModelAdapter`, `MonaiSlidingWindowAdapter`, `MonaiBundleAdapter`) propagate `geometry` onto `PredictionBundle` only when output trailing 3D spatial shapes match `geometry.shape`.

### Multi-Channel 3D Collection Inputs (`PyTorchModelAdapter`, `MonaiSlidingWindowAdapter`, `MonaiBundleAdapter`, `NNUNetV2Adapter`)

`PyTorchModelAdapter` (`.predict`, `.inspect`, `.input_gradient`), `MonaiSlidingWindowAdapter` (`.predict`), `MonaiBundleAdapter` (`.predict`), and `NNUNetV2Adapter` (`.predict`) share a unified multi-channel `Sequence[SpatialImage]` / `Mapping[str, SpatialImage]` validator that verifies matching 3D spatial shape, axis order, coordinate system, and affine alignment within `1e-4` mm (`GeometryError` on mismatch) before stacking channels to `(C, slice, row, column)`. Per-channel `SpatialImage.lineage` is intentionally omitted on multi-channel collection inputs so channel-0 provenance is not misattributed to other channels. `MonaiSlidingWindowAdapter` and `MonaiBundleAdapter` accept 3D `(S, R, C)`, 4D `(C, S, R, C)`, and 5D `(B, C, S, R, C)` inputs.

### Selective Forward-Hook Inspection (`PyTorchModelAdapter.inspect`)

1. Snapshot per-submodule `.training` flags, set `eval()`, and register PyTorch forward hooks solely on explicitly requested layer names under `torch.no_grad()`.
2. Each hook invocation records `call_index` (incremented per call so reused modules are tracked without overwriting) and computes bounded-memory chunked descriptive scalar summaries (`mean`, `std`, `min`, `max`, `l2_norm`, `zero_fraction`, `nonfinite_count`, and axis-1 `channel_means`) from a `.detach()` copy (upcasting `bfloat16` to `float32` before NumPy conversion) without altering the forward tensor returned downstream.
3. Raw `float32` activation arrays are **discarded by default** (`retain_arrays=False`) and otherwise capped by `max_retained_bytes` (default 16 MiB).
4. In `try ... finally`, remove every hook handle and restore each submodule's original `.training` flag directly without clobbering mixed-mode submodules—even when forward execution raises an exception.

### Target-Specific Input Gradients (`PyTorchModelAdapter.input_gradient`)

Given `TargetSpec(output_name, source, class_index, reduction, voxel_index, roi_mask, roi_source)`:

1. Build differentiable scalar $S(x)$ directly from `logits`, `softmax(logits, dim=1)` / `sigmoid(logits)` (upcasting `float16`/`bfloat16` logits to `float32` prior to reduction), or `continuous_maps` inside `torch.enable_grad()`.
2. Verify that $S(x)$ remains differentiable with respect to $x$ (`requires_grad` and `grad_fn` present, raising `ContractViolationError` otherwise) and compute exact input gradient via:
   $$\nabla_x S(x) = \text{torch.autograd.grad}(S(x), x, \text{retain\_graph}=\text{False}, \text{create\_graph}=\text{False})[0]$$
   so model parameter `.grad` buffers remain untouched (`None`).
3. Un-expand leading singleton `(batch, channel)` dimensions added solely for 5D adapter normalization so `input_gradient.shape` matches the caller's input volume.

## 3. Parameters & Safeguards

- `PredictionBundle`: rejects arrays in `probabilities` outside `[-1e-6, 1.0 + 1e-6]` or containing NaN/Inf.
- `TargetSpec`: requires `roi_source` in `{"ground_truth", "prediction", "external"}` whenever `roi_mask` is supplied; rejects empty ROI masks and forbids `class_index is None` on multi-channel outputs.
- `inspect(..., max_retained_bytes=16 * 1024 * 1024)`: prevents memory exhaustion on large 3D feature maps (e.g., `32 x 128^3 float32 = 256 MiB`).

## 4. Rejection Conditions & Findings

- **Fatal errors:**
  - `CapabilityError(UnsupportedInputError)`: `inspect()` or `input_gradient()` called on `CallableModelAdapter`, or `TargetSpec.source="probabilities"` requested when softmax/sigmoid is disabled on a logits model.
  - `ContractViolationError`: cross-split patient overlap, inconsistent patient labels when stratifying, out-of-range probabilities, empty ROI masks, invalid `ModelTask` / `ModelCapability` values, conflicting `feature_names` vs. `estimator.feature_names_in_` in `ScikitLearnModelAdapter`, non-differentiable target scalar in `input_gradient()`, or ambiguous 4D `PredictionBundle` outputs lacking explicit `output_axes` in `resolve_channel_axis`.
  - `InputError`: unknown layer names in `inspect()`, out-of-bounds `class_index` / `voxel_index`, or mismatched input dimensionality.
- **Non-fatal findings:**
  - `layer_not_executed` (`warning`): requested layer was never invoked during forward execution.
  - `activation_budget_exceeded` (`warning`): `retain_arrays=True` exceeded `max_retained_bytes`; descriptive statistics preserved without array retention.
  - `tuple_activation_output` (`warning`): hooked layer returned a tuple/list; element 0 inspected.

## 5. Known Limitations

- Forward-pass activations and input gradients are **descriptive**, not causal clinical explanations or localization guarantees.
- Input gradients evaluate sensitivity of a local linear approximation $\nabla_x S(x)$ at $x$ and do not substitute for attribution sanity checks (`compare_attribution_randomization`, deletion faithfulness, controlled occlusion).
- Sliding-window / patch-based 3D models (`MonaiSlidingWindowAdapter`, `NNUNetV2Adapter`) expose prediction-only capabilities; whole-volume activations and gradients require explicit patch coordinate aggregation and are not exposed.
- External adapters intentionally require explicit trust opt-ins (`trust_bundle_code=True`, `allow_unsafe_pickle=True`) for code-bearing configs or legacy pickle checkpoints; prefer `weights_only=True` checkpoints.

## 6. Validation Evidence & References

- `tests/unit/test_splits.py`: permutation-invariant patient splitting, stratified balance, leakage rejection, deterministic grouped K-fold, leave-site-out validation, and leak-free nested CV splitting (`nested_splits`, `NestedSplitFold`, `NestedSplitPlan`).
- `tests/unit/test_model_contracts.py`: `CapabilityError` negotiation, probability bounds, ROI provenance.
- `tests/contracts/test_optional_torch.py`: clean error when `torch` extra is absent.
- `tests/scientific/test_pytorch_adapter.py`: native PyTorch forward parity, closed-form linear Conv3d transpose-convolution & quadratic analytical gradient checks (`< 1e-5`), parameter `.grad is None`, hook removal under exception, reused module `call_index`, dead-ReLU `zero_fraction == 1.0`.
- `tests/unit/test_external_seg_adapters.py` and `tests/scientific/test_sklearn_and_monai_adapters.py`: injected nnU-Net predictor and MONAI bundle adapters, pre-parse config scanning, `trust_bundle_code`/`allow_unsafe_pickle` gates, path containment, provenance hashing, and capability honesty.
- References:
  - Adebayo J et al. *Sanity Checks for Saliency Maps*. NeurIPS 2018.
  - Arun N et al. *Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging*. Radiology: Artificial Intelligence 2021;3(6):e200267.
  - Ronneberger O, Fischer P, Brox T. *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015 (`arXiv:1505.04597`).
  - Çiçek Ö et al. *3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation*. MICCAI 2016 (`arXiv:1606.06650`).
