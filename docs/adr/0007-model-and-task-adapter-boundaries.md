# ADR-0007: Model and Task Adapter Boundaries (Capability Negotiation)

- **Status:** Proposed (not yet implemented)
- **Date:** 2026-12-11

## Context

PyNumbra must support diverse model families (PyTorch/MONAI, nnU-Net, scikit-learn, ONNX, remote callables) across classification, segmentation, survival, and dose tasks without fabricating unsupported internals.

## Decision

Separate `ModelAdapter` (execution, optional hooks/gradients/interventions), `TaskAdapter` (target selection, output semantics, metrics), and `AnalysisPlugin` (declared capability requirements). Operations whose capability requirements are unmet by a model adapter must fail explicitly.

## Consequences

- Black-box/prediction-only models remain first-class without fake gradient or activation outputs.
- Deferred from implementation until at least two real model adapters are built in Phase 2.

## Alternatives Considered

- Unified PyTorch-only wrapper or silent fallback to finite-difference approximations; rejected to avoid framework lock-in and misleading explanations.

## Open Questions

- Exact protocol signatures and sliding-window patch-aggregation semantics to be refined during the PyTorch/nnU-Net spikes.
