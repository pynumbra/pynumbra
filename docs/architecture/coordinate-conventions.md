# Coordinate Conventions and Spatial Geometry

PyNumbra adopts strict, explicit spatial conventions so voxel indices and physical coordinates never rely on implicit axis guessing.

## 1. Canonical Array Axis Order

3D image volumes use `axes = ("slice", "row", "column")`, indexed as `(k, j, i)`:

- **Axis 0 (`slice`, `k`)**: Physical slice stack axis, sorted ascending along the slice normal `n = X x Y`.
- **Axis 1 (`row`, `j`)**: Image row index (increasing downward in DICOM image display), moving along `ImageOrientationPatient[3:6]` (`Y`) with step `PixelSpacing[0]` mm.
- **Axis 2 (`column`, `i`)**: Image column index (increasing left-to-right in DICOM image display), moving along `ImageOrientationPatient[0:3]` (`X`) with step `PixelSpacing[1]` mm.

This matches NumPy memory layout `(rows, cols)` per slice and `SimpleITK.GetArrayFromImage()` `(z, y, x)` axis order.

## 2. Physical World Coordinate System (DICOM LPS)

Canonical world coordinates are in **millimeters (mm)** in **DICOM Patient LPS**:

- `+x`: Patient **Left** (from right toward left)
- `+y`: Patient **Posterior** (from anterior toward posterior)
- `+z`: Patient **Superior** (from inferior toward superior)

## 3. Voxel-to-World Affine Matrix

`SpatialGeometry.affine` is a 4x4 float64 homogeneous matrix `A` mapping array-order indices `[k, j, i, 1]^T` to world coordinates `[x, y, z, 1]^T` in mm:

```text
[ x ]   [ s_slice * n_x   s_row * Y_x   s_col * X_x   IPP_0x ] [ k ]
[ y ] = [ s_slice * n_y   s_row * Y_y   s_col * X_y   IPP_0y ] [ j ]
[ z ]   [ s_slice * n_z   s_row * Y_z   s_col * X_z   IPP_0z ] [ i ]
[ 1 ]   [       0               0             0          1   ] [ 1 ]
```

where:
- `X = ImageOrientationPatient[:3]`, `Y = ImageOrientationPatient[3:6]`, `n = X x Y`
- `s_row = PixelSpacing[0]` (row spacing, mm), `s_col = PixelSpacing[1]` (column spacing, mm)
- `s_slice` is the uniform spacing along `n` between sorted `ImagePositionPatient` origins
- `IPP_0` is the `ImagePositionPatient` of the first sorted slice (`k = 0`)

Because `n = X x Y` and column order is `[n, Y, X]`, `det(A[:3, :3]) < 0` (left-handed in array-index order).

## 4. Interoperability with SimpleITK, NIfTI, and 3D Slicer

| System | Array Axis Order | World Basis | Relationship to PyNumbra |
| --- | --- | --- | --- |
| **PyNumbra** | `(slice, row, column)` | LPS (mm) | Canonical `A[:, :3] = [s_slice*n, s_row*Y, s_col*X]` |
| **SimpleITK (`GetArrayFromImage`)** | `(slice, row, column)` | LPS (mm) | `GetSpacing() == spacing[::-1]`; `GetDirection()[:, ::-1] == direction`; `GetOrigin() == origin` |
| **NIfTI / NiBabel** | `(i, j, k)` typically | **RAS** (mm) | Basis flip `diag(-1, -1, 1, 1) @ A` converts LPS to RAS without changing array order |
| **3D Slicer** | Internal ITK | **RAS** (mm) | Slicer displays RAS externally while DICOM files remain LPS |

Use `lps_to_ras_points(points)` or `geometry.to_coordinate_system("RAS")` to convert explicitly.
