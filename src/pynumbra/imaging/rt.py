# SPDX-License-Identifier: Apache-2.0
"""Validated DICOM-RT ingestion: RTDOSE, RTSTRUCT (with rasterization), and RTPLAN.

All spatial coordinates follow PyNumbra's canonical DICOM patient LPS convention
in millimeters and ``("slice", "row", "column")`` voxel axis order.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from pydicom.dataset import Dataset

from pynumbra.artifacts.hashing import sha256_file
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import GeometryTolerance, SpatialGeometry, lps_to_ras_points
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import (
    GeometryError,
    InputError,
    MissingMetadataError,
    UnsupportedInputError,
)
from pynumbra.imaging._tags import (
    optional_float,
    optional_int,
    optional_str,
    optional_transfer_syntax_uid,
    read_dicom_file,
    require_float,
    require_float_seq,
    require_int,
    require_str,
)
from pynumbra.imaging.dicom_geometry import (
    slice_normal,
    sort_and_validate_positions,
    stack_affine,
    validate_orientation,
)

__all__ = [
    "RTDOSE_SOP_CLASS_UID",
    "RTPLAN_SOP_CLASS_UID",
    "RTSTRUCT_SOP_CLASS_UID",
    "RTBeamSummary",
    "RTContour",
    "RTDose",
    "RTPlan",
    "RTStruct",
    "RTStructure",
    "load_rtdose",
    "load_rtplan",
    "load_rtstruct",
]

RTDOSE_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.481.2"
RTSTRUCT_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.481.3"
RTPLAN_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.481.5"

_SUPPORTED_RT_TRANSFER_SYNTAXES: frozenset[str] = frozenset(
    {
        "1.2.840.10008.1.2",
        "1.2.840.10008.1.2.1",
        "1.2.840.10008.1.2.1.99",
        "1.2.840.10008.1.2.5",
    }
)
_DEFAULT_TOLERANCE = GeometryTolerance()


def _read_rt_file(path: str | Path) -> tuple[Path, Dataset]:
    p = Path(path)
    if not p.exists():
        raise InputError(f"DICOM-RT file does not exist: {p}")
    if not p.is_file():
        raise InputError(f"DICOM-RT path is not a file: {p}")
    try:
        ds = read_dicom_file(p, stop_before_pixels=False)
    except Exception as exc:
        raise InputError(f"Failed to read DICOM-RT file {p.name}: {exc}") from exc
    return p, ds


def _require_float_list(ds: Dataset, keyword: str) -> list[float]:
    if keyword not in ds:
        raise MissingMetadataError(keyword, n_files=1)
    elem = ds.data_element(keyword)
    if elem is None or elem.value is None:
        raise MissingMetadataError(keyword, n_files=1)
    raw = elem.value
    if isinstance(raw, str | bytes):
        raise InputError(f"DICOM attribute '{keyword}' must be a numeric sequence.")
    try:
        vals = [float(v) for v in raw]
    except (TypeError, ValueError) as exc:
        raise InputError(f"DICOM attribute '{keyword}' contains non-numeric values.") from exc
    if not vals or not all(np.isfinite(vals)):
        raise InputError(f"DICOM attribute '{keyword}' must contain finite numbers.")
    return vals


def _get_sequence(ds: Dataset, keyword: str) -> Sequence[Dataset]:
    if keyword not in ds:
        return ()
    elem = ds.data_element(keyword)
    if elem is None or elem.value is None:
        return ()
    return cast(Sequence[Dataset], elem.value)


# ---------------------------------------------------------------------------
# RTDOSE
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RTDose:
    """Loaded and validated 3D DICOM RTDOSE volume in Gray (``"Gy"``).

    Parameters
    ----------
    image : SpatialImage
        3D float32 dose grid in ``("slice", "row", "column")`` order with
        ``intensity_unit="Gy"`` and LPS physical affine geometry (mm).
    dose_units : str
        Validated DICOM ``DoseUnits`` (``"GY"``).
    dose_type : str
        DICOM ``DoseType`` (e.g., ``"PHYSICAL"``).
    dose_summation_type : str
        DICOM ``DoseSummationType`` (e.g., ``"PLAN"``, ``"FRACTION"``, ``"BEAM"``).
    dose_grid_scaling : float
        Positive DICOM ``DoseGridScaling`` multiplier applied to raw pixels.
    referenced_plan_uid : str | None
        Optional referenced RTPLAN ``SOPInstanceUID`` (excluded from sanitized summary).
    transfer_syntax_uid : str
        DICOM ``TransferSyntaxUID`` of the RTDOSE file.
    source_file_sha256 : str
        SHA-256 hex digest of the source RTDOSE file.
    findings : tuple[Finding, ...]
        Non-fatal diagnostic findings.
    tolerance : GeometryTolerance
        Geometric tolerances applied during grid validation.
    """

    image: SpatialImage
    dose_units: str
    dose_type: str
    dose_summation_type: str
    dose_grid_scaling: float
    referenced_plan_uid: str | None
    transfer_syntax_uid: str
    source_file_sha256: str
    findings: tuple[Finding, ...]
    tolerance: GeometryTolerance

    def summary(self) -> dict[str, Any]:
        """Return a sanitized geometry and dose summary without UIDs or file paths."""
        geom = self.image.geometry
        arr64 = np.asarray(self.image.array, dtype=np.float64)
        p01, p50, p99 = (float(v) for v in np.percentile(arr64, [1.0, 50.0, 99.0]))
        geom_dict = geom.to_dict()
        geom_dict["extent_mm"] = [
            float(dim * sp) for dim, sp in zip(geom.shape, geom.spacing, strict=True)
        ]
        return {
            "geometry": geom_dict,
            "dose": {
                "unit": self.image.intensity_unit,
                "dtype": str(self.image.array.dtype),
                "dose_units_tag": self.dose_units,
                "dose_type": self.dose_type,
                "dose_summation_type": self.dose_summation_type,
                "dose_grid_scaling": self.dose_grid_scaling,
                "min_gy": float(np.min(arr64)),
                "max_gy": float(np.max(arr64)),
                "mean_gy": float(np.mean(arr64)),
                "percentiles_gy": {"p01": p01, "p50": p50, "p99": p99},
                "voxel_count": int(self.image.array.size),
            },
            "acquisition": {
                "modality": "RTDOSE",
                "transfer_syntax_uid": self.transfer_syntax_uid,
                "has_referenced_plan": self.referenced_plan_uid is not None,
            },
        }


def load_rtdose(
    path: str | Path,
    *,
    tolerance: GeometryTolerance = _DEFAULT_TOLERANCE,
) -> RTDose:
    """Validate and load a 3D DICOM RTDOSE file into Gray (``"Gy"``).

    Parameters
    ----------
    path : str | pathlib.Path
        Path to a DICOM Part-10 RTDOSE file.
    tolerance : GeometryTolerance, optional
        Positional (mm) and orientation tolerances.

    Returns
    -------
    RTDose
        Validated 3D dose grid in ``("slice", "row", "column")`` float32 Gy order.
    """
    file_path, ds = _read_rt_file(path)

    modality = require_str(ds, "Modality")
    if modality != "RTDOSE":
        raise UnsupportedInputError(f"Expected Modality 'RTDOSE', got '{modality}'.")
    sop_class = require_str(ds, "SOPClassUID")
    if sop_class != RTDOSE_SOP_CLASS_UID:
        raise UnsupportedInputError(
            f"Unsupported SOPClassUID '{sop_class}'; expected RT Dose Storage."
        )

    ts_uid = optional_transfer_syntax_uid(ds)
    if ts_uid is None:
        raise MissingMetadataError("TransferSyntaxUID", n_files=1)
    if ts_uid not in _SUPPORTED_RT_TRANSFER_SYNTAXES:
        raise UnsupportedInputError(f"Unsupported TransferSyntaxUID '{ts_uid}' for RTDOSE.")

    dose_units = require_str(ds, "DoseUnits").upper()
    if dose_units != "GY":
        raise UnsupportedInputError(
            f"Unsupported DoseUnits '{dose_units}'; only absolute Gray ('GY') is supported."
        )
    dose_type = require_str(ds, "DoseType")
    dose_summation = require_str(ds, "DoseSummationType")
    scaling = require_float(ds, "DoseGridScaling")
    if scaling <= 0.0:
        raise InputError(f"DoseGridScaling must be positive, got {scaling}.")

    samples = require_int(ds, "SamplesPerPixel")
    if samples != 1:
        raise UnsupportedInputError(f"Expected SamplesPerPixel=1 for RTDOSE, got {samples}.")
    photo = require_str(ds, "PhotometricInterpretation")
    if photo != "MONOCHROME2":
        raise UnsupportedInputError(
            f"Unsupported PhotometricInterpretation '{photo}'; expected MONOCHROME2."
        )
    bits_alloc = require_int(ds, "BitsAllocated")
    if bits_alloc not in (16, 32):
        raise UnsupportedInputError(
            f"Unsupported BitsAllocated={bits_alloc} for RTDOSE; expected 16 or 32."
        )
    pixel_rep = require_int(ds, "PixelRepresentation")
    if pixel_rep != 0:
        raise UnsupportedInputError(
            f"Unsupported PixelRepresentation={pixel_rep} for RTDOSE; expected unsigned (0)."
        )

    rows = require_int(ds, "Rows")
    cols = require_int(ds, "Columns")
    n_frames = require_int(ds, "NumberOfFrames")
    if n_frames < 2:
        raise GeometryError(
            f"RTDOSE requires at least 2 frames for 3D geometry, got NumberOfFrames={n_frames}."
        )
    ps = require_float_seq(ds, "PixelSpacing", 2)
    if ps[0] <= 0.0 or ps[1] <= 0.0:
        raise GeometryError(f"PixelSpacing values must be positive, got {ps}.")
    iop = require_float_seq(ds, "ImageOrientationPatient", 6)
    ipp0 = np.array(require_float_seq(ds, "ImagePositionPatient", 3), dtype=np.float64)
    for_uid = require_str(ds, "FrameOfReferenceUID")

    offsets = _require_float_list(ds, "GridFrameOffsetVector")
    if len(offsets) != n_frames:
        raise GeometryError(
            f"GridFrameOffsetVector length ({len(offsets)}) does not match "
            f"NumberOfFrames ({n_frames})."
        )
    if abs(offsets[0]) > tolerance.position_mm:
        raise UnsupportedInputError(
            "Non-zero first GridFrameOffsetVector element (absolute Z legacy mode) "
            f"is unsupported (got {offsets[0]})."
        )

    row_dir, col_dir = validate_orientation(iop, tolerance)
    normal = slice_normal(row_dir, col_dir)
    ipps = np.array([ipp0 + offset * normal for offset in offsets], dtype=np.float64)
    order, slice_spacing, _ = sort_and_validate_positions(ipps, normal, tolerance)

    try:
        raw = ds.pixel_array
    except Exception as exc:
        raise InputError(f"Failed to decode RTDOSE pixel data: {exc}") from exc
    if raw.shape != (n_frames, rows, cols):
        raise InputError(
            f"Decoded RTDOSE pixel shape {raw.shape} does not match header "
            f"({n_frames}, {rows}, {cols})."
        )

    dose_gy = np.empty((n_frames, rows, cols), dtype=np.float32)
    for dst_idx, src_idx in enumerate(order):
        dose_gy[dst_idx] = (raw[int(src_idx)].astype(np.float64) * scaling).astype(np.float32)
    affine = stack_affine(
        row_dir=row_dir,
        col_dir=col_dir,
        pixel_spacing_rc=(ps[0], ps[1]),
        first_ipp=ipps[int(order[0])],
        slice_spacing=slice_spacing,
        normal=normal,
    )
    geometry = SpatialGeometry(
        shape=(n_frames, rows, cols),
        affine=affine,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
        frame_of_reference_uid=for_uid,
    )

    findings: list[Finding] = []
    if not np.array_equal(order, np.arange(n_frames)):
        findings.append(
            Finding(
                code="rtdose_frames_reordered",
                message="RTDOSE frames were reordered to ascend along the slice normal.",
                severity="info",
            )
        )

    ref_plan_uid: str | None = None
    ref_plans = _get_sequence(ds, "ReferencedRTPlanSequence")
    if ref_plans:
        ref_plan_uid = optional_str(ref_plans[0], "ReferencedSOPInstanceUID")

    lineage = (
        ProcessingStep(
            name="dicom.rtdose_grid_scale",
            parameters={
                "dose_units": dose_units,
                "dose_type": dose_type,
                "dose_summation_type": dose_summation,
                "dose_grid_scaling": float(scaling),
                "slice_spacing_mm": float(slice_spacing),
                "output_unit": "Gy",
                "output_dtype": "float32",
            },
        ),
    )
    image = SpatialImage(array=dose_gy, geometry=geometry, intensity_unit="Gy", lineage=lineage)
    return RTDose(
        image=image,
        dose_units=dose_units,
        dose_type=dose_type,
        dose_summation_type=dose_summation,
        dose_grid_scaling=scaling,
        referenced_plan_uid=ref_plan_uid,
        transfer_syntax_uid=ts_uid,
        source_file_sha256=sha256_file(file_path),
        findings=tuple(findings),
        tolerance=tolerance,
    )


# ---------------------------------------------------------------------------
# RTSTRUCT
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class RTContour:
    """Single 2D/3D contour polyline belonging to an :class:`RTStructure`.

    Parameters
    ----------
    geometric_type : str
        DICOM ``ContourGeometricType`` (typically ``"CLOSED_PLANAR"``).
    points_lps : numpy.ndarray
        Read-only ``(N, 3)`` float64 array of contour vertices in DICOM LPS (mm).
    """

    geometric_type: str
    points_lps: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Freeze contour vertex coordinates."""
        pts = np.array(self.points_lps, dtype=np.float64, copy=True)
        pts.flags.writeable = False
        object.__setattr__(self, "points_lps", pts)


@dataclass(frozen=True, eq=False)
class RTStructure:
    """Named anatomical or target ROI parsed from a DICOM RTSTRUCT."""

    roi_number: int
    name: str
    interpreted_type: str | None
    frame_of_reference_uid: str | None
    display_color: tuple[int, int, int] | None
    contours: tuple[RTContour, ...]


def _rasterize_polygon_2d(
    rows: int,
    cols: int,
    poly_j: NDArray[np.float64],
    poly_i: NDArray[np.float64],
) -> NDArray[np.bool_]:
    """Vectorized even-odd point-in-polygon rasterization at integer voxel centers ``(j, i)``."""
    n_verts = len(poly_j)
    if n_verts < 3:
        return np.zeros((rows, cols), dtype=np.bool_)

    # Restrict bounding box to speed up rasterization on large 512x512 grids
    j_min = max(0, int(np.floor(np.min(poly_j))))
    j_max = min(rows - 1, int(np.ceil(np.max(poly_j))))
    i_min = max(0, int(np.floor(np.min(poly_i))))
    i_max = min(cols - 1, int(np.ceil(np.max(poly_i))))
    mask = np.zeros((rows, cols), dtype=np.bool_)
    if j_min > j_max or i_min > i_max:
        return mask

    jj = np.arange(j_min, j_max + 1, dtype=np.float64)[:, None]
    ii = np.arange(i_min, i_max + 1, dtype=np.float64)[None, :]
    sub = np.zeros((j_max - j_min + 1, i_max - i_min + 1), dtype=np.bool_)

    y0 = poly_j
    x0 = poly_i
    y1 = np.roll(poly_j, -1)
    x1 = np.roll(poly_i, -1)

    for idx in range(n_verts):
        ya = float(y0[idx])
        yb = float(y1[idx])
        xa = float(x0[idx])
        xb = float(x1[idx])
        if ya == yb:
            continue
        crosses_y = (ya > jj) != (yb > jj)
        if not np.any(crosses_y):
            continue
        x_int = xa + (jj - ya) * (xb - xa) / (yb - ya)
        sub ^= crosses_y & (ii < x_int)

    mask[j_min : j_max + 1, i_min : i_max + 1] = sub
    return mask


@dataclass(frozen=True, eq=False)
class RTStruct:
    """Loaded DICOM RTSTRUCT contour set with reference-grid mask rasterization."""

    structures: tuple[RTStructure, ...]
    frame_of_reference_uid: str | None
    source_file_sha256: str
    findings: tuple[Finding, ...]

    @property
    def structure_names(self) -> tuple[str, ...]:
        """Ordered tuple of ROI names present in the structure set."""
        return tuple(s.name for s in self.structures)

    def get_structure(self, name: str) -> RTStructure:
        """Return the :class:`RTStructure` matching ``name`` exactly."""
        for struct in self.structures:
            if struct.name == name:
                return struct
        raise InputError(
            f"Structure '{name}' not found in RTSTRUCT. Available structures: "
            + ", ".join(self.structure_names)
        )

    def rasterize(
        self,
        name: str,
        reference_geometry: SpatialGeometry,
        *,
        slice_tolerance: float = 0.1,
        require_frame_of_reference_match: bool = True,
    ) -> SpatialImage:
        """Rasterize a closed-planar ROI onto ``reference_geometry`` as a boolean mask.

        Uses DICOM PS3.3 C.8.8.6.1 XOR even-odd semantics for multiple contours
        on the same slice (supporting interior holes). Fails loudly if
        ``FrameOfReferenceUID`` does not match or contours do not align with
        reference slice planes.

        Parameters
        ----------
        name : str
            Exact ROI name in ``self.structure_names``.
        reference_geometry : SpatialGeometry
            Target 3D voxel grid (e.g., from a co-registered CT or RTDOSE).
        slice_tolerance : float, optional
            Maximum allowed deviation (in slice-index units) of contour vertices
            from an integer reference slice plane. Defaults to ``0.1``.
        require_frame_of_reference_match : bool, optional
            If ``True`` (default), require matching ``FrameOfReferenceUID`` between
            the structure and ``reference_geometry``.

        Returns
        -------
        SpatialImage
            3D boolean mask with ``intensity_unit="mask"`` on ``reference_geometry``.
        """
        struct = self.get_structure(name)
        struct_for = struct.frame_of_reference_uid or self.frame_of_reference_uid
        if require_frame_of_reference_match and (
            reference_geometry.frame_of_reference_uid is None
            or struct_for is None
            or struct_for != reference_geometry.frame_of_reference_uid
        ):
            raise GeometryError(
                f"FrameOfReferenceUID mismatch when rasterizing ROI '{name}' onto "
                "reference geometry; explicit registration is required."
            )

        if not struct.contours:
            raise GeometryError(f"Structure '{name}' contains no contour polygons.")

        n_slices, rows, cols = reference_geometry.shape
        mask = np.zeros((n_slices, rows, cols), dtype=np.bool_)

        for contour in struct.contours:
            if contour.geometric_type != "CLOSED_PLANAR":
                raise UnsupportedInputError(
                    f"Unsupported ContourGeometricType '{contour.geometric_type}' in ROI "
                    f"'{name}'; only CLOSED_PLANAR contours are supported."
                )
            pts = (
                lps_to_ras_points(contour.points_lps)
                if reference_geometry.coordinate_system == "RAS"
                else contour.points_lps
            )
            idx = reference_geometry.world_to_index(pts)
            k_vals = idx[:, 0]
            k_nearest = round(float(np.mean(k_vals)))
            max_k_dev = float(np.max(np.abs(k_vals - k_nearest)))
            if max_k_dev > slice_tolerance:
                raise GeometryError(
                    f"Contour in ROI '{name}' is not co-planar with reference slice planes "
                    f"(max slice-index deviation {max_k_dev:.3f} > {slice_tolerance})."
                )
            if k_nearest < 0 or k_nearest >= n_slices:
                raise GeometryError(
                    f"Contour slice index {k_nearest} in ROI '{name}' is outside "
                    f"reference volume depth [0, {n_slices - 1}]."
                )
            slice_mask = _rasterize_polygon_2d(rows, cols, idx[:, 1], idx[:, 2])
            mask[k_nearest] ^= slice_mask

        lineage = (
            ProcessingStep(
                name="dicom.rtstruct_rasterize",
                parameters={
                    "roi_name": struct.name,
                    "n_contours": len(struct.contours),
                    "slice_tolerance": float(slice_tolerance),
                    "hole_semantics": "xor_even_odd",
                },
            ),
        )
        return SpatialImage(
            array=mask,
            geometry=reference_geometry,
            intensity_unit="mask",
            lineage=lineage,
        )

    def summary(self) -> dict[str, Any]:
        """Return a sanitized summary of structures without UIDs, labels, or file paths."""
        return {
            "modality": "RTSTRUCT",
            "n_structures": len(self.structures),
            "structures": [
                {
                    "roi_number": s.roi_number,
                    "name": s.name,
                    "interpreted_type": s.interpreted_type,
                    "n_contours": len(s.contours),
                    "n_points": int(sum(c.points_lps.shape[0] for c in s.contours)),
                }
                for s in self.structures
            ],
        }


def load_rtstruct(path: str | Path) -> RTStruct:
    """Validate and load a DICOM RTSTRUCT file."""
    file_path, ds = _read_rt_file(path)

    modality = require_str(ds, "Modality")
    if modality != "RTSTRUCT":
        raise UnsupportedInputError(f"Expected Modality 'RTSTRUCT', got '{modality}'.")
    sop_class = require_str(ds, "SOPClassUID")
    if sop_class != RTSTRUCT_SOP_CLASS_UID:
        raise UnsupportedInputError(
            f"Unsupported SOPClassUID '{sop_class}'; expected RT Structure Set Storage."
        )

    roi_seq = _get_sequence(ds, "StructureSetROISequence")
    if not roi_seq:
        raise MissingMetadataError("StructureSetROISequence", n_files=1)

    obs_by_num: dict[int, str | None] = {}
    for obs in _get_sequence(ds, "RTROIObservationsSequence"):
        ref_num = optional_int(obs, "ReferencedROINumber")
        if ref_num is not None:
            obs_by_num[ref_num] = optional_str(obs, "RTROIInterpretedType")

    contours_by_num: dict[int, tuple[tuple[int, int, int] | None, list[RTContour]]] = {}
    for rc in _get_sequence(ds, "ROIContourSequence"):
        ref_num = optional_int(rc, "ReferencedROINumber")
        if ref_num is None:
            continue
        color: tuple[int, int, int] | None = None
        if "ROIDisplayColor" in rc:
            raw_c = rc.data_element("ROIDisplayColor")
            if raw_c is not None and raw_c.value is not None and len(raw_c.value) == 3:
                color = (int(raw_c.value[0]), int(raw_c.value[1]), int(raw_c.value[2]))

        parsed_contours: list[RTContour] = []
        for c_item in _get_sequence(rc, "ContourSequence"):
            gtype = optional_str(c_item, "ContourGeometricType") or "UNKNOWN"
            n_pts = require_int(c_item, "NumberOfContourPoints")
            coords = _require_float_list(c_item, "ContourData")
            if len(coords) != 3 * n_pts:
                raise GeometryError(
                    f"ContourData length ({len(coords)}) does not match "
                    f"3 * NumberOfContourPoints ({3 * n_pts})."
                )
            pts_arr = np.asarray(coords, dtype=np.float64).reshape(n_pts, 3)
            parsed_contours.append(RTContour(geometric_type=gtype, points_lps=pts_arr))
        contours_by_num[ref_num] = (color, parsed_contours)

    structures: list[RTStructure] = []
    for_uids: set[str] = set()
    for roi in roi_seq:
        roi_num = require_int(roi, "ROINumber")
        roi_name = require_str(roi, "ROIName")
        roi_for = optional_str(roi, "ReferencedFrameOfReferenceUID")
        if roi_for is not None:
            for_uids.add(roi_for)
        color, c_list = contours_by_num.get(roi_num, (None, []))
        structures.append(
            RTStructure(
                roi_number=roi_num,
                name=roi_name,
                interpreted_type=obs_by_num.get(roi_num),
                frame_of_reference_uid=roi_for,
                display_color=color,
                contours=tuple(c_list),
            )
        )

    top_for = optional_str(ds, "FrameOfReferenceUID")
    if top_for is None and len(for_uids) == 1:
        top_for = next(iter(for_uids))

    findings: list[Finding] = []
    if len(for_uids) > 1:
        findings.append(
            Finding(
                code="multiple_frames_of_reference",
                message="RTSTRUCT references multiple FrameOfReferenceUID values across ROIs.",
                severity="warning",
            )
        )

    return RTStruct(
        structures=tuple(structures),
        frame_of_reference_uid=top_for,
        source_file_sha256=sha256_file(file_path),
        findings=tuple(findings),
    )


# ---------------------------------------------------------------------------
# RTPLAN
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RTBeamSummary:
    """Sanitized beam metadata extracted from a DICOM RTPLAN."""

    beam_number: int
    beam_type: str | None
    radiation_type: str | None
    treatment_delivery_type: str | None
    n_control_points: int | None
    meterset: float | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize beam metadata to a JSON-safe dictionary."""
        return {
            "beam_number": self.beam_number,
            "beam_type": self.beam_type,
            "radiation_type": self.radiation_type,
            "treatment_delivery_type": self.treatment_delivery_type,
            "n_control_points": self.n_control_points,
            "meterset": self.meterset,
        }


@dataclass(frozen=True)
class RTPlan:
    """Sanitized radiotherapy plan metadata (research inspection only; not deliverable QA)."""

    rt_plan_geometry: str | None
    n_fractions: int | None
    n_beams: int
    beams: tuple[RTBeamSummary, ...]
    prescription_dose_gy: float | None
    frame_of_reference_uid: str | None
    source_file_sha256: str
    findings: tuple[Finding, ...]

    def summary(self) -> dict[str, Any]:
        """Return a sanitized RTPLAN summary without UIDs, free-text labels, or file paths."""
        return {
            "modality": "RTPLAN",
            "rt_plan_geometry": self.rt_plan_geometry,
            "n_fractions": self.n_fractions,
            "n_beams": self.n_beams,
            "prescription_dose_gy": self.prescription_dose_gy,
            "beams": [b.to_dict() for b in self.beams],
        }


def load_rtplan(path: str | Path) -> RTPlan:
    """Validate and inspect metadata from a DICOM RTPLAN file."""
    file_path, ds = _read_rt_file(path)

    modality = require_str(ds, "Modality")
    if modality != "RTPLAN":
        raise UnsupportedInputError(f"Expected Modality 'RTPLAN', got '{modality}'.")
    sop_class = require_str(ds, "SOPClassUID")
    if sop_class != RTPLAN_SOP_CLASS_UID:
        raise UnsupportedInputError(
            f"Unsupported SOPClassUID '{sop_class}'; expected RT Plan Storage."
        )

    plan_geom = optional_str(ds, "RTPlanGeometry")
    for_uid = optional_str(ds, "FrameOfReferenceUID")

    n_fractions: int | None = None
    metersets: dict[int, float] = {}
    fg_seq = _get_sequence(ds, "FractionGroupSequence")
    if fg_seq:
        n_fractions = optional_int(fg_seq[0], "NumberOfFractionsPlanned")
        for ref_beam in _get_sequence(fg_seq[0], "ReferencedBeamSequence"):
            bnum = optional_int(ref_beam, "ReferencedBeamNumber")
            mset = optional_float(ref_beam, "BeamMeterset")
            if bnum is not None and mset is not None:
                metersets[bnum] = mset

    prescription_gy: float | None = None
    for ref_dose in _get_sequence(ds, "DoseReferenceSequence"):
        target_rx = optional_float(ref_dose, "TargetPrescriptionDose")
        if target_rx is not None:
            prescription_gy = target_rx
            break

    beams: list[RTBeamSummary] = []
    for beam in _get_sequence(ds, "BeamSequence"):
        bnum = require_int(beam, "BeamNumber")
        beams.append(
            RTBeamSummary(
                beam_number=bnum,
                beam_type=optional_str(beam, "BeamType"),
                radiation_type=optional_str(beam, "RadiationType"),
                treatment_delivery_type=optional_str(beam, "TreatmentDeliveryType"),
                n_control_points=optional_int(beam, "NumberOfControlPoints"),
                meterset=metersets.get(bnum),
            )
        )

    findings: list[Finding] = []
    if len(fg_seq) > 1:
        findings.append(
            Finding(
                code="multiple_fraction_groups",
                message=(
                    f"RTPLAN contains {len(fg_seq)} fraction groups; summary reports "
                    "the first fraction group only."
                ),
                severity="info",
            )
        )

    return RTPlan(
        rt_plan_geometry=plan_geom,
        n_fractions=n_fractions,
        n_beams=len(beams),
        beams=tuple(beams),
        prescription_dose_gy=prescription_gy,
        frame_of_reference_uid=for_uid,
        source_file_sha256=sha256_file(file_path),
        findings=tuple(findings),
    )
