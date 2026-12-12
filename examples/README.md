# PyNumbra Examples

Self-contained examples using deterministic synthetic DICOM CT data only (no patient data).

- [`inspect_synthetic_ct.py`](inspect_synthetic_ct.py): writes a shuffled synthetic CT series, loads and validates its 3D Hounsfield Unit volume and LPS geometry, cross-checks a voxel coordinate by hand, converts LPS to RAS, and exports a reproducible case manifest.

Run with:

```sh
uv run python examples/inspect_synthetic_ct.py
```
