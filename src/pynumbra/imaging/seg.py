# SPDX-License-Identifier: Apache-2.0
"""Validated DICOM Segmentation Storage (SEG) loader."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydicom.dataset import Dataset

from pynumbra.artifacts.hashing import sha256_file
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import GeometryTolerance, SpatialGeometry
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import (
    ContractViolationError,
    GeometryError,
    InputError,
    MissingMetadataError,
    UnsupportedInputError,
)
from pynumbra.imaging._tags import (
    optional_str,
    optional_transfer_syntax_uid,
    read_dicom_file,
    require_int,
    require_str,
)
from pynumbra.imaging.dicom_discovery import SEG_STORAGE_UID
from pynumbra.imaging.dicom_geometry import (
    slice_normal,
    sort_and_validate_positions,
    stack_affine,
    validate_orientation,
)

__all__ = ["DicomSegment", "DicomSegmentation", "load_dicom_seg"]

_DEFAULT_TOLERANCE = GeometryTolerance()
_SUPPORTED_TRANSFER_SYNTAXES: frozenset[str] = frozenset(
    {
        "1.2.840.10008.1.2",
        "1.2.840.10008.1.2.1",
        "1.2.840.10008.1.2.1.99",
        "1.2.840.10008.1.2.5",
    }
)


@dataclass(frozen=True)
class DicomSegment:
    """Single parsed segment inside a :class:`DicomSegmentation`."""

    segment_number: int
    label: str
    algorithm_type: str | None
    mask: SpatialImage


@dataclass(frozen=True, eq=False)
class DicomSegmentation:
    """Loaded multi-segment DICOM SEG object aligned in LPS space."""

    segments: tuple[DicomSegment, ...]
    masks: dict[str, SpatialImage]
    frame_of_reference_uid: str
    segmentation_type: str
    findings: tuple[Finding, ...]
    source_file_sha256: str

    @property
    def segment_labels(self) -> tuple[str, ...]:
        """Return ordered segment labels."""
        return tuple(seg.label for seg in self.segments)

    def summary(self) -> dict[str, Any]:
        """Return a sanitized summary without patient identifiers or raw UIDs."""
        return {
            "segmentation_type": self.segmentation_type,
            "n_segments": len(self.segments),
            "segment_labels": list(self.segment_labels),
            "voxel_counts": {
                seg.label: int(np.count_nonzero(seg.mask.array)) for seg in self.segments
            },
            "findings": [f.to_dict() for f in self.findings],
        }


def _first_seq_item(ds: Dataset | None, keyword: str) -> Dataset | None:
    if ds is None or keyword not in ds:
        return None
    seq = ds.data_element(keyword)
    if seq is None or not seq.value:
        return None
    return seq.value[0]


def _extract_frame_spatial_tags(
    frame_fg: Dataset,
    shared_fg: Dataset | None,
) -> tuple[tuple[float, float], tuple[float, ...], tuple[float, float, float], int]:
    seg_id_item = _first_seq_item(frame_fg, "SegmentIdentificationSequence")
    if seg_id_item is None or "ReferencedSegmentNumber" not in seg_id_item:
        raise MissingMetadataError("ReferencedSegmentNumber", n_files=1)
    seg_num = int(seg_id_item.ReferencedSegmentNumber)

    pos_item = _first_seq_item(frame_fg, "PlanePositionSequence") or _first_seq_item(
        shared_fg, "PlanePositionSequence"
    )
    if pos_item is None or "ImagePositionPatient" not in pos_item:
        raise MissingMetadataError("ImagePositionPatient", n_files=1)
    ipp = tuple(float(v) for v in pos_item.ImagePositionPatient)
    if len(ipp) != 3:
        raise InputError(f"Expected 3 IPP coordinates in DICOM SEG frame, got {len(ipp)}.")

    ori_item = _first_seq_item(frame_fg, "PlaneOrientationSequence") or _first_seq_item(
        shared_fg, "PlaneOrientationSequence"
    )
    if ori_item is None or "ImageOrientationPatient" not in ori_item:
        raise MissingMetadataError("ImageOrientationPatient", n_files=1)
    iop = tuple(float(v) for v in ori_item.ImageOrientationPatient)
    if len(iop) != 6:
        raise InputError(f"Expected 6 IOP cosines in DICOM SEG frame, got {len(iop)}.")

    pm_item = _first_seq_item(frame_fg, "PixelMeasuresSequence") or _first_seq_item(
        shared_fg, "PixelMeasuresSequence"
    )
    if pm_item is None or "PixelSpacing" not in pm_item:
        raise MissingMetadataError("PixelSpacing", n_files=1)
    ps = tuple(float(v) for v in pm_item.PixelSpacing)
    if len(ps) != 2 or ps[0] <= 0.0 or ps[1] <= 0.0:
        raise GeometryError(f"Invalid PixelSpacing in DICOM SEG: {ps}.")

    return (ps[0], ps[1]), iop, (ipp[0], ipp[1], ipp[2]), seg_num


def _unique_label(base_label: str, existing: set[str], seg_num: int) -> str:
    clean = base_label.strip() or f"Segment_{seg_num}"
    if clean not in existing:
        return clean
    candidate = f"{clean}_{seg_num}"
    idx = 2
    while candidate in existing:
        candidate = f"{clean}_{seg_num}_{idx}"
        idx += 1
    return candidate


def load_dicom_seg(
    path: str | Path,
    *,
    reference_geometry: SpatialGeometry | None = None,
    tolerance: GeometryTolerance = _DEFAULT_TOLERANCE,
) -> DicomSegmentation:
    """Load a binary DICOM Segmentation Storage (``SEG``) object.

    Parameters
    ----------
    path : str | pathlib.Path
        Path to a DICOM ``SEG`` Part-10 file.
    reference_geometry : SpatialGeometry | None, optional
        Optional 3D reference geometry (e.g., planning CT) onto whose exact
        slices each segment frame is mapped by physical LPS normal projection.
        If ``None``, each segment's LPS geometry is reconstructed directly from
        its frame positions and orientations.
    tolerance : GeometryTolerance, optional
        Positional (mm) and orientation tolerances.

    Returns
    -------
    DicomSegmentation
        Loaded segments and boolean ``SpatialImage`` masks in LPS space.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise InputError(f"DICOM SEG path does not exist or is not a file: {p}")

    try:
        ds = read_dicom_file(p, stop_before_pixels=False)
    except Exception as exc:
        raise InputError(f"Failed to read DICOM SEG file {p.name}: {exc}") from exc

    modality = require_str(ds, "Modality")
    if modality != "SEG":
        raise UnsupportedInputError(f"Expected Modality 'SEG', got '{modality}'.")
    sop_class = require_str(ds, "SOPClassUID")
    if sop_class != SEG_STORAGE_UID:
        raise UnsupportedInputError(f"Unsupported SOPClassUID '{sop_class}' for DICOM SEG.")

    ts_uid = optional_transfer_syntax_uid(ds)
    if ts_uid is None:
        raise MissingMetadataError("TransferSyntaxUID", n_files=1)
    if ts_uid not in _SUPPORTED_TRANSFER_SYNTAXES:
        raise UnsupportedInputError(f"Unsupported TransferSyntaxUID '{ts_uid}' in DICOM SEG.")

    seg_type = require_str(ds, "SegmentationType")
    if seg_type != "BINARY":
        raise UnsupportedInputError(
            f"Unsupported SegmentationType '{seg_type}'; only 'BINARY' DICOM SEG is supported."
        )

    for_uid = require_str(ds, "FrameOfReferenceUID")
    rows = require_int(ds, "Rows")
    cols = require_int(ds, "Columns")
    if reference_geometry is not None and (
        reference_geometry.frame_of_reference_uid is not None
        and reference_geometry.frame_of_reference_uid != for_uid
    ):
        raise GeometryError(
            "DICOM SEG FrameOfReferenceUID does not match reference_geometry FrameOfReferenceUID."
        )

    seg_seq: Sequence[Dataset] = getattr(ds, "SegmentSequence", ())
    if not seg_seq:
        raise MissingMetadataError("SegmentSequence", n_files=1)

    seg_meta: dict[int, tuple[str, str | None]] = {}
    used_labels: set[str] = set()
    disambiguated = False
    for item in seg_seq:
        num = int(getattr(item, "SegmentNumber", 0))
        if num <= 0:
            raise InputError(f"Invalid SegmentNumber {num} in DICOM SEG.")
        raw_label = str(getattr(item, "SegmentLabel", f"Segment_{num}"))
        clean_raw = raw_label.strip() or f"Segment_{num}"
        label = _unique_label(raw_label, used_labels, num)
        if label != clean_raw:
            disambiguated = True
        used_labels.add(label)
        alg = optional_str(item, "SegmentAlgorithmType")
        seg_meta[num] = (label, alg)

    pffg: Sequence[Dataset] = getattr(ds, "PerFrameFunctionalGroupsSequence", ())
    if not pffg:
        raise MissingMetadataError("PerFrameFunctionalGroupsSequence", n_files=1)
    shared_fg_seq: Sequence[Dataset] = getattr(ds, "SharedFunctionalGroupsSequence", ())
    shared_fg = shared_fg_seq[0] if shared_fg_seq else None

    try:
        pixel_arr = np.asarray(ds.pixel_array)
    except Exception as exc:
        raise InputError(f"Failed to decode DICOM SEG pixel_array: {exc}") from exc

    if pixel_arr.ndim == 2:
        pixel_arr = pixel_arr[np.newaxis, :, :]
    if pixel_arr.ndim != 3 or pixel_arr.shape != (len(pffg), rows, cols):
        raise InputError(
            f"DICOM SEG pixel_array shape {pixel_arr.shape} does not match "
            f"({len(pffg)}, {rows}, {cols})."
        )

    frames_by_seg: dict[
        int, list[tuple[int, tuple[float, float], tuple[float, ...], tuple[float, float, float]]]
    ] = {}
    for frame_idx, fg in enumerate(pffg):
        ps, iop, ipp, seg_num = _extract_frame_spatial_tags(fg, shared_fg)
        if seg_num not in seg_meta:
            raise ContractViolationError(
                f"Frame {frame_idx} references unknown SegmentNumber {seg_num}."
            )
        frames_by_seg.setdefault(seg_num, []).append((frame_idx, ps, iop, ipp))

    findings: list[Finding] = []
    if disambiguated:
        findings.append(
            Finding(
                code="dicom_seg_duplicate_labels_disambiguated",
                severity="info",
                message="Duplicate SegmentLabel entries were disambiguated with SegmentNumber.",
            )
        )

    parsed_segments: list[DicomSegment] = []
    mask_dict: dict[str, SpatialImage] = {}

    for seg_num, (label, alg) in sorted(seg_meta.items()):
        seg_frames = frames_by_seg.get(seg_num, [])
        if not seg_frames:
            if reference_geometry is None:
                raise GeometryError(f"Segment {label!r} (#{seg_num}) contains 0 frames.")
            empty_mask = np.zeros(reference_geometry.shape, dtype=np.bool_)
            mask_img = SpatialImage(
                array=empty_mask,
                geometry=reference_geometry,
                intensity_unit="mask",
                lineage=(
                    ProcessingStep(
                        name="dicom.load_seg",
                        parameters={"segment_number": seg_num, "label": label, "n_frames": 0},
                    ),
                ),
            )
            parsed_segments.append(DicomSegment(seg_num, label, alg, mask_img))
            mask_dict[label] = mask_img
            continue

        ps0 = seg_frames[0][1]
        iop0 = seg_frames[0][2]
        row_dir, col_dir = validate_orientation(iop0, tolerance)
        normal = slice_normal(row_dir, col_dir)

        for _, ps_f, iop_f, _ in seg_frames[1:]:
            if not np.allclose(ps_f, ps0, rtol=1e-6, atol=0.0):
                raise GeometryError(f"Inconsistent PixelSpacing within segment {label!r}.")
            if np.max(np.abs(np.array(iop_f) - np.array(iop0))) > tolerance.orientation:
                raise GeometryError(f"Inconsistent orientation within segment {label!r}.")

        if reference_geometry is not None:
            if (rows, cols) != reference_geometry.shape[1:]:
                raise GeometryError(
                    f"DICOM SEG slice shape ({rows}, {cols}) does not match reference "
                    f"{reference_geometry.shape[1:]}."
                )
            ref_dir = reference_geometry.direction
            # ref_dir columns are (slice_dir, row_dir, col_dir) in LPS; check row/col alignment
            if not (
                np.allclose(ref_dir[:, 2], row_dir, atol=tolerance.orientation)
                and np.allclose(ref_dir[:, 1], col_dir, atol=tolerance.orientation)
            ):
                raise GeometryError(
                    f"DICOM SEG orientation for {label!r} does not match reference_geometry."
                )
            inv_ref = np.linalg.inv(reference_geometry.affine)
            out_mask = np.zeros(reference_geometry.shape, dtype=np.bool_)
            n_ref_slices = reference_geometry.shape[0]
            for frame_idx, _, _, ipp in seg_frames:
                vox_pos = inv_ref @ np.array([ipp[0], ipp[1], ipp[2], 1.0], dtype=np.float64)
                k_round = round(float(vox_pos[0]))
                if (
                    abs(float(vox_pos[0]) - k_round) > tolerance.position_mm
                    or abs(float(vox_pos[1])) > tolerance.position_mm
                    or abs(float(vox_pos[2])) > tolerance.position_mm
                    or k_round < 0
                    or k_round >= n_ref_slices
                ):
                    raise GeometryError(
                        f"DICOM SEG frame {frame_idx} ({label!r}) does not align with any "
                        f"reference slice within {tolerance.position_mm} mm (voxel={vox_pos[:3]})."
                    )
                out_mask[k_round] |= pixel_arr[frame_idx].astype(np.bool_)
            geom = reference_geometry
        else:
            ipps = np.array([f[3] for f in seg_frames], dtype=np.float64)
            order, slice_sp, _ = sort_and_validate_positions(ipps, normal, tolerance)
            out_mask = np.stack(
                [pixel_arr[seg_frames[int(i)][0]].astype(np.bool_) for i in order], axis=0
            )
            aff = stack_affine(
                row_dir=row_dir,
                col_dir=col_dir,
                pixel_spacing_rc=ps0,
                first_ipp=ipps[int(order[0])],
                slice_spacing=slice_sp,
                normal=normal,
            )
            geom = SpatialGeometry(
                shape=out_mask.shape,
                affine=aff,
                axes=("slice", "row", "column"),
                coordinate_system="LPS",
                frame_of_reference_uid=for_uid,
            )

        mask_img = SpatialImage(
            array=out_mask,
            geometry=geom,
            intensity_unit="mask",
            lineage=(
                ProcessingStep(
                    name="dicom.load_seg",
                    parameters={
                        "segment_number": seg_num,
                        "label": label,
                        "n_frames": len(seg_frames),
                    },
                ),
            ),
        )
        parsed_segments.append(DicomSegment(seg_num, label, alg, mask_img))
        mask_dict[label] = mask_img

    return DicomSegmentation(
        segments=tuple(parsed_segments),
        masks=mask_dict,
        frame_of_reference_uid=for_uid,
        segmentation_type=seg_type,
        findings=tuple(findings),
        source_file_sha256=sha256_file(p),
    )
