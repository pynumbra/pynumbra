# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from pynumbra.artifacts import (
    MANIFEST_SCHEMA,
    MANIFEST_SCHEMA_VERSION,
    CaseManifest,
    aggregate_sha256,
    sha256_array,
    sha256_file,
    software_environment,
    write_manifest,
)
from pynumbra.core import CaseRef, Finding
from pynumbra.errors import InputError


def test_sha256_array_matches_independent_hashlib() -> None:
    arr = np.array([[1.5, -2.25], [0.0, 3.0]], dtype=np.float32)
    expected_bytes = (
        b"pynumbra-array-v1\x00<f4\x00"
        + b"2,2\x00"
        + np.ascontiguousarray(arr, dtype="<f4").tobytes(order="C")
    )
    expected = hashlib.sha256(expected_bytes).hexdigest()
    assert sha256_array(arr) == expected

    # Big-endian view produces identical canonical digest
    be_arr = arr.astype(">f4")
    assert sha256_array(be_arr) == expected


def test_aggregate_sha256_is_order_independent(tmp_path) -> None:
    f1 = tmp_path / "a.bin"
    f2 = tmp_path / "b.bin"
    f1.write_bytes(b"alpha")
    f2.write_bytes(b"beta")

    d1 = sha256_file(f1)
    d2 = sha256_file(f2)
    assert aggregate_sha256([d1, d2]) == aggregate_sha256([d2, d1])


def test_manifest_json_determinism_and_atomic_write(tmp_path) -> None:
    env = software_environment()
    assert {"pynumbra", "python", "numpy", "pydicom", "platform"} <= set(env)

    manifest = CaseManifest(
        case=CaseRef(case_id="SUBJ-01", timepoint="baseline"),
        inputs={"b": 2, "a": 1},
        outputs={"pixel_data_sha256": "0" * 64},
        processing={"steps": []},
        environment=env,
        findings=(Finding(code="info_note", message="All good.", severity="info"),),
        limitations=("Research use only.",),
    )
    text_1 = manifest.to_json()
    text_2 = manifest.to_json()
    assert text_1 == text_2

    parsed = json.loads(text_1)
    assert parsed["schema"] == MANIFEST_SCHEMA
    assert parsed["schema_version"] == MANIFEST_SCHEMA_VERSION

    out_path = tmp_path / "nested" / "case.manifest.json"
    write_manifest(manifest, out_path)
    assert out_path.read_text(encoding="utf-8") == text_1

    with pytest.raises(InputError, match="already exists"):
        write_manifest(manifest, out_path, overwrite=False)

    write_manifest(manifest, out_path, overwrite=True)
    assert out_path.read_text(encoding="utf-8") == text_1
