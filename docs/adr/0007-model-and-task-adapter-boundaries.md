# ADR-0007: Model and Task Adapter Boundaries (Capability Negotiation)

- **Status:** Accepted (updated 2026-12-12)
- **Date:** 2026-12-11 (accepted 2026-12-12)

## Context

PyNumbra must support diverse model families (PyTorch/MONAI, nnU-Net, scikit-learn, ONNX, remote callables) across classification, segmentation, regression, survival, and dose prediction tasks without fabricating unsupported internals.

## Decision

Separate `ModelAdapter` (execution, optional hooks/gradients/interventions), `TaskAdapter` (target selection, output semantics, metrics), and `AnalysisPlugin` (declared capability requirements). Operations whose capability requirements are unmet by a model adapter must fail explicitly via `CapabilityError(UnsupportedInputError)`.

Implemented in `pynumbra.models.contracts`:

- `ModelCapability` (`predict`, `logits`, `probabilities`, `activations`, `gradients`, `intervene`, `uncertainty`)
- `ModelSpec` (declared capabilities, task, input axes, output names, SHA-256 checkpoint fingerprint)
- `PredictionBundle` (explicit separation of raw `logits`, `[0, 1]`-bounded `probabilities`, boolean `masks`, and `continuous_maps` with spatial geometry and lineage)
- `TargetSpec` (explicit output name, representation source, class index, reduction, and ROI provenance)
- `ActivationSummary`, `InspectionResult`, `GradientResult`, and `ModelAdapter` protocol

Validated across two contrasting adapters:

1. `CallableModelAdapter` (pure Python/NumPy, prediction-only — explicitly rejects `inspect()` and `input_gradient()` with `CapabilityError`).
2. `PyTorchModelAdapter` (optional `[torch]` extra — supports `predict()`, selective forward-hook `inspect()`, and target-specific `input_gradient()`).

## Consequences

- Black-box/prediction-only models remain first-class without fake gradient or activation outputs.
- Uncalibrated logits are never silently stored or differentiated as probabilities.
- `TaskAdapter` and `AnalysisPlugin` interfaces will be promoted in subsequent Phase 2 milestones alongside evaluation metrics and attribution controls.

## Alternatives Considered

- Unified PyTorch-only wrapper or silent fallback to finite-difference approximations; rejected to avoid framework lock-in and misleading explanations.

## Open Questions

- Exact sliding-window patch-aggregation semantics to be refined during the nnU-Net v2 integration spike.
