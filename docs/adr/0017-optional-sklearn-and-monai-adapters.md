# ADR-0017: Optional Scikit-Learn and MONAI Sliding-Window Model Adapters

- **Status:** Accepted
- **Date:** 2026-12-12
- **Related:** ADR-0002, ADR-0007, ADR-0014, ADR-0016

## Context

`PyTorchModelAdapter` (`torch` extra) wraps whole-volume PyTorch models cleanly, but biomedical AI studies rely on two additional model ecosystems with distinct contracts:
1. Classical/tabular/radiomic/multi-omic estimators in `scikit-learn` operating on 2D `FeatureTable` matrices (often inside `Pipeline` objects with imputers/scalers) that lack neural layer hooks and autograd.
2. Whole-volume 3D segmentation models in `MONAI` executed via tiled `sliding_window_inference`, where each forward pass evaluates only a local ROI crop rather than a coherent whole-volume activation/gradient map.

## Decision

1. **Lazy optional extras (`[sklearn]` and `[monai]`):**
   - Declare `sklearn = ["scikit-learn>=1.5"]` (`BSD-3-Clause`) and `monai = ["monai>=1.4", "torch>=2.4"]` (`Apache-2.0`) under `[project.optional-dependencies]`.
   - Enforce AST checks (`tests/unit/test_architecture.py`) prohibiting static imports of `sklearn` or `monai` anywhere in `src/pynumbra/`; both load via `importlib.import_module` inside adapter methods/constructors and raise `UnsupportedInputError` with exact extra installation hints when absent.
2. **Strict feature-order & missing-modality guarantees (`ScikitLearnModelAdapter`):**
   - Reject unfitted estimators (`ContractViolationError` via `check_is_fitted`).
   - Validate `FeatureTable.feature_names` exact ordering (never silently permuting columns) and propagate missing-modality errors cleanly in `predict_case(case, modality=...)`.
   - Expose `PREDICT`, plus `PROBABILITIES` (`predict_proba`) and/or `LOGITS` (`decision_function`) when genuinely present; reject `inspect()` and `input_gradient()` with `CapabilityError`.
3. **Sliding-window capability honesty (`MonaiSlidingWindowAdapter`):**
   - Execute `monai.inferers.sliding_window_inference` without mutating baseline `module.training` state, preserving raw `logits` alongside optional `softmax`/`sigmoid` `probabilities` and recording tiling parameters (`roi_size`, `overlap`, `mode`, `sw_batch_size`) in `ProcessingStep` lineage.
   - Omit `ACTIVATIONS` and `GRADIENTS` rather than pretending stitched tiled patch passes represent coherent whole-volume internals; users needing patch-level activations or gradients pass explicit patches to `PyTorchModelAdapter`.

## Consequences

- `pynumbra` core remains lightweight (`numpy`, `pydicom`) across Python `3.11`–`3.15` while first-class adapters bridge tabular multi-omics (`FeatureTable`/`MultimodalCase`) and whole-volume 3D MONAI inference cleanly.
