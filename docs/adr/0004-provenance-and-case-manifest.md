# ADR-0004: Provenance and Case Manifest Strategy

- **Status:** Accepted (minimal manifest); Proposed (content-addressed store)
- **Date:** 2026-12-11

## Context

Research workflows require reproducible, privacy-conscious records of source inputs, software versions, processing tolerances, and derived outputs without leaking patient metadata.

## Decision

Emit deterministic, schema-versioned `CaseManifest` JSON files (`pynumbra.case_manifest` v0.1.0) with canonical SHA-256 digests (`sha256_file`, `sha256_array`, `aggregate_sha256`), atomic `os.replace` writes, and zero wall-clock timestamps, identifiers, UIDs, or local paths.

## Consequences

- Identical inputs in the same environment yield byte-identical JSON manifests.
- Digests are pseudonymous, not anonymous: holders of source DICOMs can recompute hashes.

## Alternatives Considered

- Immediate MLflow/SQLite tracking database or wall-clock timestamps; rejected as premature and non-deterministic.

## Open Questions

- Add keyed-HMAC identifier options and content-addressed artifact caching in a later milestone.
