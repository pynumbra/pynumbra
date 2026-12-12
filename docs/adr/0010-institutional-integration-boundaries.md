# ADR-0010: Institutional Integration Boundaries

- **Status:** Accepted in principle (legal/institutional review pending)
- **Date:** 2026-12-11

## Context

PyNumbra is an open-source research library developed independently of any hospital PACS, EHR, or clinical LLM infrastructure.

## Decision

Enforce a five-tier separation: (1) general-purpose public core, (2) public research extensions, (3) disease-specific research projects, (4) institutional clinical datasets, and (5) institutional models/integrations. Core PyNumbra must never depend on private institutional infrastructure, datasets, or credentials.

## Consequences

- Core remains portable, public, and free of PHI or proprietary bindings.
- Any future institutional integration must live in separate, appropriately authorized external adapter packages.

## Alternatives Considered

- Adding institution-specific connectors or clinical defaults to core; rejected for portability, privacy, and IP clarity.

## Open Questions

- Formal ownership, employment/appointment IP disclosure, and license review remain pending (`docs/project/ip-and-boundaries.md`).
