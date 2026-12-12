# ADR-0006: Scientific Testing Philosophy

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

Smoke tests that only verify code runs without raising exceptions can mask subtle coordinate flips, swapped spacings, or off-by-one rescaling bugs.

## Decision

Enforce five distinct test tiers: unit contract invariants, analytical/hand-computed scientific ground-truth tests (`tests/scientific/`), explicit rejection contracts (`tests/contracts/`), CLI/privacy/reproducibility integration tests (`tests/integration/`), and independent reference-oracle parity (`tests/reference/` with SimpleITK). Generate deterministic synthetic fixtures at runtime; never commit `.dcm` or clinical data.

## Consequences

- Catches geometric, rescale, and privacy regressions before release; requires `>=90%` branch coverage.
- Reference tests run as a dedicated CI job so core tests remain lightweight.

## Alternatives Considered

- Relying on static `.dcm` fixtures or execution-only unit tests; rejected for copyright/privacy and scientific rigor reasons.

## Open Questions

- Add RTDOSE/DVH analytical phantoms and adapter conformance suites in future milestones.
