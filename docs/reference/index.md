# Technical Reference

Authoritative lookup documentation for PyNumbra's public Python contracts, CLI, structured findings, and local Studio interface.

```{toctree}
:maxdepth: 1

cli
findings-catalog
studio-api
```

## Reference Pages

| Page | Scope | Status |
| --- | --- | --- |
| [API Reference](../api.md) | Autodoc listing of exported modules (`pynumbra.core`, `pynumbra.imaging`, `pynumbra.models`, `pynumbra.evaluation`, `pynumbra.analysis`, `pynumbra.artifacts`, `pynumbra.viz`, `pynumbra.studio`, and `pynumbra.errors`). | **Live** |
| {doc}`cli` | Complete `pynumbra` CLI subcommands, flags, defaults, exit codes, and `--json` privacy contracts. | **Live** |
| {doc}`findings-catalog` | AST-verified catalog of structured `Finding` codes, severities, emitting functions, and remediations across all subsystems. | **Live** |
| {doc}`studio-api` | Localhost HTTP `GET`/`POST` routes, built-in presets, `StudioSession` schema `2.0`, security boundaries, and zero-frontend-math contract. | **Live** |
| [Scientific Method Cards](../methods/README.md) | Equations, tolerances, explicit rejections, limitations, and validation test links for every implemented method. | **Live** |
| [Architecture Overview](../architecture/overview.md) | Strict package layering, dependency policy, and module boundaries. | **Live** |
| [Coordinate Conventions](../architecture/coordinate-conventions.md) | Canonical `("slice", "row", "column")` arrays, DICOM LPS affines, and NIfTI/Slicer RAS conversions. | **Live** |
| [Case Manifest Specification](../architecture/case-manifest.md) | Deterministic JSON manifest schema and privacy guarantees. | **Live** |
| [Architecture Decision Records (ADRs 0001–0030)](../adr/README.md) | Design rationale and status of every major architectural and scientific commitment. | **Live** |
