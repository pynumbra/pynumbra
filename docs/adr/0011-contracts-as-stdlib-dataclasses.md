# ADR-0011: Core Contracts as Stdlib Frozen Dataclasses

- **Status:** Accepted (revisit when schema migration complexity grows)
- **Date:** 2026-12-11

## Context

Core contracts (`SpatialGeometry`, `SpatialImage`, `CaseRef`, `CaseManifest`) need immutability, strict runtime validation, zero extra runtime dependencies, and clean NumPy array handling.

## Decision

Implement v0.1 contracts using Python standard-library `@dataclass(frozen=True)` with explicit `__post_init__` validation and `.to_dict()` JSON serializers, deferring `pydantic`.

## Consequences

- Zero schema-library runtime dependencies and direct control over read-only NumPy array views (`flags.writeable = False`).
- Complex nested config/CLI validation later may justify introducing `pydantic` optionally or in v0.2+.

## Alternatives Considered

- `pydantic>=2`: strong JSON schema generation, but adds dependency weight and custom NumPy array handling overhead not yet needed.

## Open Questions

- Re-evaluate `pydantic` when `ModelSpec`, `AnalysisRequest`, and experiment config files are added.
