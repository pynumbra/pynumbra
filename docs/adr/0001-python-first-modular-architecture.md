# ADR-0001: Python-First Modular Local-First Architecture

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

PyNumbra aims to unify biomedical AI data ingestion, model introspection, validation, and artifact export without requiring cloud services or GPU servers for core analysis.

## Decision

Build PyNumbra as a modular, offline-capable Python library using `src`-layout with strict inward layering (`core` -> `artifacts` -> `imaging` -> `cli`) enforced by AST tests.

## Consequences

- Runs locally on standard CPU hardware; core contracts remain testable without ML frameworks or viewers.
- Future modules (`models`, `tasks`, `inspect`, `rt`) must respect core independence and justify new packages with real implementations.

## Alternatives Considered

- Monolithic research scripts or a microservice/web backend; rejected due to maintenance burden and unnecessary operational complexity.

## Open Questions

- None for v0.1; remote worker job serialization is deferred until large-scale 3D model inference needs it.
