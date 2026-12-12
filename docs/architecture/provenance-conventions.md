# Provenance and Third-Party Attribution Conventions

## Dataset & Model Cards (Future Milestones)

When PyNumbra adds dataset ingestion adapters and model adapters, each benchmark dataset recipe and registered model will maintain structured provenance metadata:

- **Dataset provenance:** Public source URL/DOI, access date, license/DUA terms, cohort inclusion criteria, de-identification verification status, checksums (`sha256`), and known biases/limitations. Raw clinical or imaging files must never be committed to Git.
- **Model provenance:** Framework/runtime, architecture identifier, checkpoint SHA-256 digest, training split provenance, preprocessing contract, declared capabilities, and research-use-only scope.

## Third-Party Code & Dependency Provenance

1. **Prefer installing over copying:** Depend on established open-source packages via `pyproject.toml` (core or optional extras) rather than vendoring source code.
2. **Verify license compatibility before adding any dependency or snippet:**
   - Required dependencies must be permissive and Apache-2.0 compatible (e.g., BSD, MIT, Apache-2.0).
   - Copyleft packages (GPL, AGPL) must **never** become required dependencies.
   - Any copied or adapted code snippet requires verified origin, compatible license, `NOTICE`/SPDX attribution, and an ADR entry before merging.
3. **External data checksums:** Any download helper for public benchmarks must verify SHA-256 digests and store data outside the Git tree (`.gitignore` blocks imaging and checkpoint extensions).
