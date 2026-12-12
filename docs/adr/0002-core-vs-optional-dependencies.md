# ADR-0002: Core vs. Optional Dependencies and Tooling

- **Status:** Accepted
- **Date:** 2026-12-11

## Context

The foundation pass must remain lightweight and avoid pulling heavyweight ML, visualization, or copyleft dependencies into base installs.

## Decision

Keep runtime dependencies minimal (`numpy>=2.0`, `pydicom>=3.0`), place SimpleITK in a `reference` dependency group, use stdlib `argparse` for the CLI, and standardize on `uv` / `uv_build` with Ruff and strict Pyright.

## Consequences

- Fast, clean installs (`<10` runtime packages); easy cross-platform wheel builds.
- Compressed DICOM syntaxes, NIfTI, PyTorch, and RT tools will be added later as explicit optional extras.

## Alternatives Considered

- Depending directly on SimpleITK, MONAI, or `click`/`typer`; rejected to prevent heavy binary footprints and premature coupling.

## Open Questions

- Revisit `requires-python = ">=3.11"` vs. SPEC 0 (`>=3.12`) before 0.1.0 release, since NumPy 2.5+ dropped Python 3.11.
