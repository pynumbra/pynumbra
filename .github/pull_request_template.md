## Summary

Describe the change, scientific rationale, and scope.

## Checklist

- [ ] `uv run ruff check .` and `uv run ruff format --check .` pass
- [ ] `uv run pyright` passes
- [ ] `uv run pytest --cov --cov-report=term-missing` passes (>=90% coverage)
- [ ] Scientific or geometry changes include analytical expected values and (where applicable) reference comparisons (`tests/reference`)
- [ ] No patient identifiers, PHI, clinical data, `.dcm` fixtures, or institutional credentials are included
- [ ] Documentation, `CHANGELOG.md` (`Unreleased`), and ADRs updated as needed
- [ ] Any new runtime dependency or external code provenance is justified in an ADR and `docs/architecture/dependency-strategy.md`
