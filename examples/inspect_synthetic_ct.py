# SPDX-License-Identifier: Apache-2.0
"""Minimal example: create a synthetic DICOM CT phantom, load it, and verify geometry."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from pynumbra import CaseRef, build_case_manifest, load_ct_series, write_manifest
from pynumbra.core import lps_to_ras_points
from pynumbra.imaging import SyntheticCTSpec, write_synthetic_ct_series


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dicom_dir = Path(tmp) / "phantom_ct"
        spec = SyntheticCTSpec(
            shape=(8, 32, 32),
            pixel_spacing=(0.8, 0.6),
            slice_spacing=2.5,
            origin=(-20.0, -15.0, -30.0),
        )
        write_synthetic_ct_series(dicom_dir, spec=spec, filename_order="shuffled")

        ct = load_ct_series(dicom_dir)
        summary = ct.summary()
        print("Loaded shape (slice, row, column):", summary["geometry"]["shape"])
        print("Spacing (mm):", summary["geometry"]["spacing_mm"])
        print("Orientation codes:", summary["geometry"]["orientation_codes"])

        # Hand-check voxel (k=3, j=10, i=5) via the DICOM patient coordinate formula
        idx = (3, 10, 5)
        world_lps = ct.image.geometry.index_to_world(idx)
        manual_lps = (
            np.array(spec.origin)
            + idx[0] * spec.slice_spacing * np.cross(spec.row_direction, spec.column_direction)
            + idx[1] * spec.pixel_spacing[0] * np.array(spec.column_direction)
            + idx[2] * spec.pixel_spacing[1] * np.array(spec.row_direction)
        )
        assert np.allclose(world_lps, manual_lps, atol=1e-6)
        world_ras = lps_to_ras_points(world_lps)
        print(f"Voxel {idx} -> LPS (mm): {world_lps.tolist()} | RAS (mm): {world_ras.tolist()}")

        manifest_path = Path(tmp) / "phantom.manifest.json"
        manifest = build_case_manifest(ct, case=CaseRef(case_id="EXAMPLE-001", timepoint="tp0"))
        write_manifest(manifest, manifest_path)
        print("Manifest schema:", json.loads(manifest_path.read_text(encoding="utf-8"))["schema"])


if __name__ == "__main__":
    main()
