# ADR-0003: Spatial Data Representation and Coordinate Conventions

- **Status:** Accepted (v0.1)
- **Date:** 2026-12-11

## Context

Medical imaging bugs frequently stem from mismatched axis ordering `(k, j, i)` vs `(i, j, k)`, swapped `PixelSpacing` `(row, col)`, or silent LPS/RAS confusion.

## Decision

Represent 3D volumes in explicit `("slice", "row", "column")` axis order paired with `SpatialGeometry` holding a 4x4 float64 voxel-to-LPS affine (mm), never inferred from array shape. Provide explicit `lps_to_ras_points` and `to_coordinate_system("RAS")` conversions.

## Consequences

- Matches NumPy per-slice `(Rows, Columns)` and `SimpleITK.GetArrayFromImage()` axis order while preserving full 3D oblique affines.
- Array-order affine is left-handed (`det < 0`); downstream NIfTI/RAS exporters must account for basis/axis conventions explicitly.

## Alternatives Considered

- `(x, y, z)` RAS array-reordered canonicalization; rejected to avoid transposing/flipping raw voxel arrays during ingestion.

## Open Questions

- Confirm exact NIfTI axis permutation policy when `nibabel` export is introduced.
