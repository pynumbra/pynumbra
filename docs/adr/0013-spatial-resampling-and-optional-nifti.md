# ADR-0013: Core Spatial Resampling and Optional NIfTI Interchange (`nifti` Extra)

- **Status:** Accepted
- **Date:** 2026-12-12

## Context

Phase 1 Weeks 3–4 require aligning heterogeneous CT, RTSTRUCT mask, and RTDOSE grids onto a single physical voxel grid and exporting aligned overlays for visual inspection in 3D Slicer without bloating core dependencies.

## Decision

1. Implement `AffineTransform` and pull-mapping `resample_image` in pure NumPy inside `pynumbra.core` (zero new runtime dependencies), enforcing nearest-neighbor interpolation for masks (`intensity_unit="mask"` / `dtype=bool`), trilinear default for continuous volumes, and explicit `ProcessingStep("spatial.resample", ...)` lineage with `inverse_exact=False`.
2. Add `nibabel>=5.0` (`MIT`, pure Python) as an optional extra (`[project.optional-dependencies] nifti`) imported lazily via `importlib.import_module` exclusively inside `pynumbra.imaging.nifti` (never top-level or inside `core/`/`artifacts/`).
3. Provide `align_rt_case` and `export_for_slicer` in `pynumbra.imaging.pipeline` to produce co-registered CT, mask, dose NIfTI-1 files (`sform`/`qform` code 1) and deterministic manifests.

## Consequences

- Base installs remain lightweight (`numpy`, `pydicom`).
- Resampling and NIfTI double-oblique RAS/LPS round-trips are cross-validated directly against `SimpleITK.Resample` and `SimpleITK.ReadImage`.

## Alternatives Considered

- Implementing a custom NIfTI-1 binary writer with `struct`: rejected per ADR-0005 (reuse MIT-licensed `nibabel` to avoid subtle `qform`/quaternion bugs).
- Requiring SimpleITK or `nibabel` in base `dependencies`: rejected per ADR-0002.

## Open Questions

- Add B-spline / deformable displacement-field resampling in Phase 4 (Week 18 adaptive RT) when needed.
