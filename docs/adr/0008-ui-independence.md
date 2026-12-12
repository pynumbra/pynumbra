# ADR-0008: User-Interface Independence

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

Coupling scientific logic to a desktop GUI or web frontend hinders reproducibility, automated testing, and headless cluster execution.

## Decision

Keep the entire scientific library (`core`, `artifacts`, `imaging`, and future analysis modules) independent of any GUI or web framework. Expose workflows through Python APIs and a thin CLI (`pynumbra`), with file-based interchange to established viewers (such as 3D Slicer) prioritized over custom viewers.

## Consequences

- Every workflow is scriptable, headless-CI testable, and reproducible.
- Any future dashboard consumes exported manifests/overlays and never recomputes metrics silently.

## Alternatives Considered

- Building an embedded FastAPI/React viewer in the foundation pass; rejected as premature scope creep.

## Open Questions

- Reassess lightweight local inspection dashboards only after core model and evaluation contracts stabilize.
