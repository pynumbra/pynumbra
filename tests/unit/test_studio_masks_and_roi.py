# SPDX-License-Identifier: Apache-2.0
"""Unit tests for delimiter-aware ROI selection and Studio multi-mask contracts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from pynumbra import SpatialGeometry, SpatialImage, StudioCaseBundle, StudioSession
from pynumbra.cli.main import _select_primary_roi_name
from pynumbra.errors import ContractViolationError, InputError


def _make_volume_and_mask(
    shape: tuple[int, int, int] = (4, 8, 8),
    *,
    fill_slice: int | None = None,
) -> SpatialImage:
    geom = SpatialGeometry(
        shape=shape,
        affine=np.diag([2.0, 1.0, 1.0, 1.0]),
        coordinate_system="LPS",
    )
    arr = np.zeros(shape, dtype=np.bool_)
    if fill_slice is not None:
        arr[fill_slice, 1:3, 1:3] = True
    return SpatialImage(array=arr, geometry=geom, intensity_unit="mask")


def _make_ct(shape: tuple[int, int, int] = (4, 8, 8)) -> SpatialImage:
    geom = SpatialGeometry(
        shape=shape,
        affine=np.diag([2.0, 1.0, 1.0, 1.0]),
        coordinate_system="LPS",
    )
    return SpatialImage(
        array=np.zeros(shape, dtype=np.float32),
        geometry=geom,
        intensity_unit="HU",
    )


def test_select_primary_roi_name_handles_delimiters_and_priority() -> None:
    """Delimiter-aware token matching selects GTV-1 ahead of OARs and ignores body/external."""
    nsclc_rois = [
        "Esophagus",
        "GTV-1",
        "Lung-Left",
        "Lung-Right",
        "Spinal-Cord",
        "gtv-2",
        "gtv-3",
    ]
    assert _select_primary_roi_name(nsclc_rois) == "GTV-1"

    neoplasm_rois = ["BODY", "Neoplasm, Primary", "Spinal cord"]
    assert _select_primary_roi_name(neoplasm_rois) == "Neoplasm, Primary"

    assert _select_primary_roi_name(["Esophagus", "CTV_High", "Lung"]) == "CTV_High"
    assert _select_primary_roi_name(["Lung", "PTV 60", "Cord"]) == "PTV 60"
    assert _select_primary_roi_name(["Spinal-Cord", "GTV1"]) == "GTV1"
    assert _select_primary_roi_name(["Esophagus", "PTV_60", "GTV-1"]) == "GTV-1"
    assert _select_primary_roi_name(["*Skull", "TV"]) == "TV"
    assert _select_primary_roi_name(["Activity", "Target-1"]) == "Target-1"
    assert _select_primary_roi_name(["External", "Couch"]) == "External"
    assert _select_primary_roi_name([]) is None


def test_studio_case_bundle_reference_masks_validation_and_immutability() -> None:
    """StudioCaseBundle freezes reference_masks and validates shapes and default key."""
    img = _make_ct()
    m0 = _make_volume_and_mask(fill_slice=0)
    m1 = _make_volume_and_mask(fill_slice=1)
    bad_mask = _make_volume_and_mask(shape=(2, 8, 8), fill_slice=0)

    bundle = StudioCaseBundle(
        case_id="MULTI_01",
        image=img,
        reference_mask=m1,
        reference_masks={"Esophagus": m0, "GTV-1": m1},
    )
    assert bundle.reference_mask_key == "GTV-1"
    summary = bundle.to_summary_dict()
    assert summary["available_reference_masks"] == ["Esophagus", "GTV-1"]
    assert summary["default_reference_mask_key"] == "GTV-1"

    with pytest.raises(TypeError):
        bundle.reference_masks["NEW"] = m0  # type: ignore[index]

    with pytest.raises(ContractViolationError, match="shape"):
        StudioCaseBundle(case_id="BAD_SHAPE", image=img, reference_masks={"Bad": bad_mask})

    with pytest.raises(ContractViolationError, match="non-empty"):
        StudioCaseBundle(case_id="BAD_KEY", image=img, reference_masks={"  ": m0})

    with pytest.raises(ContractViolationError, match="not present"):
        StudioCaseBundle(
            case_id="BAD_DEFAULT",
            image=img,
            reference_masks={"Esophagus": m0},
            reference_mask_key="Missing",
        )


def test_studio_session_reference_masks_roundtrip_and_legacy_load(tmp_path: Path) -> None:
    """Multi-mask persistence uses integer-indexed .npz keys and stays legacy-compatible."""
    img = _make_ct()
    masks = {
        "Esophagus": _make_volume_and_mask(fill_slice=0),
        "GTV-1": _make_volume_and_mask(fill_slice=1),
        "Neoplasm, Primary": _make_volume_and_mask(fill_slice=2),
        "Lung/Left (post-op)": _make_volume_and_mask(fill_slice=3),
    }
    session = StudioSession(
        title="Multi-mask Roundtrip",
        cases={
            "MM_01": StudioCaseBundle(
                case_id="MM_01",
                image=img,
                reference_mask=masks["GTV-1"],
                reference_masks=masks,
                reference_mask_key="GTV-1",
            )
        },
    )

    out_dir = tmp_path / "multi_mask_session"
    session_path = session.save(out_dir)
    npz_path = out_dir / "cases" / "MM_01.npz"
    with np.load(npz_path, allow_pickle=False) as npz:
        ref_keys = sorted(k for k in npz.files if k.startswith("ref_mask__"))
        assert ref_keys == ["ref_mask__0", "ref_mask__1", "ref_mask__2", "ref_mask__3"]
        for bad_fragment in ("Neoplasm", "Lung/Left", "GTV-1", "Esophagus"):
            assert all(bad_fragment not in k for k in npz.files)

    reloaded = StudioSession.load(out_dir)
    ov = reloaded.overview_dict()["cases"][0]
    assert ov["available_reference_masks"] == sorted(masks)
    assert ov["default_reference_mask_key"] == "GTV-1"

    sl_default = reloaded.slice_payload("MM_01", plane="axial", index=1)
    assert sl_default["reference_mask_key"] == "GTV-1"
    assert np.asarray(sl_default["reference_mask"]).sum() == 4

    sl_neo = reloaded.slice_payload("MM_01", plane="axial", index=2, mask_key="Neoplasm, Primary")
    assert sl_neo["reference_mask_key"] == "Neoplasm, Primary"
    assert np.asarray(sl_neo["reference_mask"]).sum() == 4

    vx_slash = reloaded.voxel_payload("MM_01", s=3, r=1, c=1, mask_key="Lung/Left (post-op)")
    assert vx_slash["reference_mask_key"] == "Lung/Left (post-op)"
    assert vx_slash["in_reference_mask"] is True
    vx_other = reloaded.voxel_payload("MM_01", s=3, r=1, c=1, mask_key="GTV-1")
    assert vx_other["in_reference_mask"] is False

    with pytest.raises(InputError, match="Unknown mask_key"):
        reloaded.slice_payload("MM_01", plane="axial", index=0, mask_key="DOES_NOT_EXIST")
    with pytest.raises(InputError, match="Unknown mask_key"):
        reloaded.voxel_payload("MM_01", s=0, r=0, c=0, mask_key="DOES_NOT_EXIST")

    # Legacy session.json without reference_masks_meta or default_reference_mask_key still loads
    raw = json.loads(session_path.read_text(encoding="utf-8"))
    raw["cases"][0].pop("reference_masks_meta", None)
    raw["cases"][0].pop("default_reference_mask_key", None)
    raw["cases"][0].pop("available_reference_masks", None)
    legacy_path = out_dir / "legacy.json"
    legacy_path.write_text(json.dumps(raw), encoding="utf-8")
    legacy = StudioSession.load(legacy_path)
    legacy_case = legacy.cases["MM_01"]
    assert legacy_case.reference_mask is not None
    assert list(legacy_case.reference_masks) == ["primary"]
    assert legacy_case.reference_mask_key == "primary"

    # Malformed array_key in reference_masks_meta fails loudly with ContractViolationError
    bad = json.loads(session_path.read_text(encoding="utf-8"))
    bad["cases"][0]["reference_masks_meta"][0]["array_key"] = "image"
    bad_path = out_dir / "bad_meta.json"
    bad_path.write_text(json.dumps(bad), encoding="utf-8")
    with pytest.raises(ContractViolationError, match="Invalid 'reference_masks_meta' array_key"):
        StudioSession.load(bad_path)
