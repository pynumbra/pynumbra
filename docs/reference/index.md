# Technical Reference

Authoritative lookup documentation for PyNumbra's public Python contracts, CLI, structured findings, and local Studio interface.

## Live Reference Pages Today

- [API Reference](../api.md) — autodoc listing of exported modules (`pynumbra.core`, `pynumbra.imaging`, `pynumbra.models`, `pynumbra.evaluation`, `pynumbra.analysis`, `pynumbra.artifacts`, `pynumbra.viz`, `pynumbra.studio`, and `pynumbra.errors`).
- [Scientific Method Cards](../methods/README.md) — equations, tolerances, explicit rejections, limitations, and validation test links for every implemented method.
- [Architecture Overview](../architecture/overview.md) — strict package layering, dependency policy, and module boundaries.
- [Coordinate Conventions](../architecture/coordinate-conventions.md) — canonical `("slice", "row", "column")` arrays, DICOM LPS affines, and NIfTI/Slicer RAS conversions.
- [Case Manifest Specification](../architecture/case-manifest.md) — deterministic JSON manifest schema and privacy guarantees.
- [Architecture Decision Records (ADRs 0001–0027)](../adr/README.md) — design rationale and status of every major architectural and scientific commitment.

## Planned Dedicated Reference Pages

| Planned Page | Scope | Status |
| --- | --- | --- |
| `api/` | Module-level API contract breakdown organized by subpackage | *Planned* |
| `cli.md` | Complete `pynumbra` CLI subcommands, flags, exit codes, and JSON schemas | *Planned* |
| `findings-catalog.md` | Machine-readable catalog of structured `Finding` codes, severities, and remediations | *Planned* |
| `studio-api.md` | Localhost HTTP routes, session schema v2.0, and zero-frontend-math contract | *Planned* |
