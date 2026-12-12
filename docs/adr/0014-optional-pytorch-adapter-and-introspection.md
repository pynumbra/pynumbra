# ADR-0014: Optional PyTorch Adapter, Hook Introspection, and Patient-Grouped Splits

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

Phase 2 of PyNumbra requires real deep-learning execution, internal activation capture, and target-specific input gradients while keeping core PyNumbra lightweight (`numpy` + `pydicom`), preventing patient data leakage in dataset splitting, and keeping 3D activation memory bounded.

## Decision

1. **Optional `torch` extra:** Add `torch>=2.4` under `[project.optional-dependencies].torch` in `pyproject.toml` (verified license expression on PyTorch `2.15.0`: `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib`). `pynumbra.models.pytorch` imports `torch` lazily via `importlib.import_module("torch")` inside functions/methods and raises `UnsupportedInputError` if omitted.
2. **Modular `models/` subpackage:** Add `src/pynumbra/models/` (allowed to import `core/`, `artifacts/`, `errors`, and `numpy`, never `pydicom` or `imaging/`), enforced by `tests/unit/test_architecture.py`.
3. **Hook safety & memory budgeting:** `PyTorchModelAdapter.inspect()` attaches forward hooks strictly to requested named layers, records every executed call index (handling reused modules), always removes handles in `finally:` even when forward fails, computes descriptive statistics by default (`retain_arrays=False`), and caps retained `float32` tensors with `max_retained_bytes` (emitting `Finding(code="activation_budget_exceeded")` instead of OOM).
4. **Parameter-isolated target gradients:** `PyTorchModelAdapter.input_gradient()` computes `torch.autograd.grad(scalar, x, retain_graph=False, create_graph=False)` against an explicit `TargetSpec` without modifying model parameter `.grad` buffers.
5. **Core patient-grouped splits:** Add `pynumbra.core.splits` (`CaseRecord`, `SplitAssignment`, `group_split_cases`) to enforce zero `patient_id` overlap across `train`/`val`/`test` deterministically in pure NumPy.

## Consequences

- Core wheel installations remain free of PyTorch and GPU binaries while `pip install "pynumbra[torch]"` enables full PyTorch introspection.
- Forward-pass activations are documented as descriptive statistics rather than causal explanations.
- Any attempt to pass overlapping patients or raw logits disguised as probabilities fails immediately at construction time.

## Alternatives Considered

- **Requiring `torch` in base dependencies:** Rejected to avoid ~130+ MB runtime dependency overhead for pure DICOM/RT users (violating ADR-0002).
- **Retaining all intermediate tensors by default:** Rejected because a single `32 x 128^3` float32 feature map consumes 256 MiB.
- **Using `.backward()` for input gradients:** Rejected because `.backward()` accumulates gradients into `model.parameters()`, mutating model state.
