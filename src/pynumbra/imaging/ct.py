# SPDX-License-Identifier: Apache-2.0
"""Validated 3D DICOM CT series loader and case manifest builder."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydicom.dataset import Dataset

from pynumbra.artifacts.environment import software_environment
from pynumbra.artifacts.hashing import aggregate_sha256, sha256_array, sha256_file
from pynumbra.artifacts.manifest import CaseManifest
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import GeometryTolerance, SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import (
    GeometryError,
    InputError,
    MissingMetadataError,
    SeriesSelectionError,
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
from pynumbra.imaging.dicom_discovery import (
    CT_IMAGE_STORAGE_UID,
    DicomSeriesSummary,
    SeriesDiscovery,
    discover_dicom_series,
)
from pynumbra.imaging.dicom_geometry import (
    slice_normal,
    sort_and_validate_positions,
    stack_affine,
    validate_orientation,
)

__all__ = ["CTSeries", "build_case_manifest", "load_ct_series"]

_ENHANCED_CT_UID = "1.2.840.10008.5.1.4.1.1.2.1"
_LEGACY_CONVERTED_ENHANCED_CT_UID = "1.2.840.10008.5.1.4.1.1.2.2"

_SUPPORTED_TRANSFER_SYNTAXES: dict[str, str] = {
    "1.2.840.10008.1.2": "Implicit VR Little Endian",
    "1.2.840.10008.1.2.1": "Explicit VR Little Endian",
    "1.2.840.10008.1.2.1.99": "Deflated Explicit VR Little Endian",
    "1.2.840.10008.1.2.5": "RLE Lossless",
}

_REQUIRED_METADATA_SPECS: tuple[tuple[str, str, int], ...] = (
    ("ImagePositionPatient", "float_seq", 3),
    ("ImageOrientationPatient", "float_seq", 6),
    ("PixelSpacing", "float_seq", 2),
    ("Rows", "int", 1),
    ("Columns", "int", 1),
    ("RescaleSlope", "float", 1),
    ("RescaleIntercept", "float", 1),
    ("FrameOfReferenceUID", "str", 1),
)


@dataclass(frozen=True)
class _ValidatedSliceHeader:
    rows: int
    columns: int
    pixel_spacing: tuple[float, float]
    iop: tuple[float, float, float, float, float, float]
    ipp: tuple[float, float, float]
    rescale_slope: float
    rescale_intercept: float
    frame_of_reference_uid: str
    sop_instance_uid: str
    transfer_syntax_uid: str
    patient_position: str | None
    slice_thickness_mm: float | None
    pixel_padding_value: int | None
    pixel_padding_range_limit: int | None
    instance_number: int | None


@dataclass(frozen=True, eq=False)
class CTSeries:
    """Loaded and geometrically validated 3D CT series in Hounsfield Units.

    Parameters
    ----------
    image : SpatialImage
        3D float32 volume in ``("slice", "row", "column")`` axis order with
        ``intensity_unit="HU"`` and explicit LPS affine geometry (mm).
    series : DicomSeriesSummary
        Discovery summary for the loaded series.
    sorted_files : tuple[pathlib.Path, ...]
        Source DICOM file paths ordered by ascending physical slice projection.
    rescale_slopes : tuple[float, ...]
        Per-slice ``RescaleSlope`` values in physical slice order.
    rescale_intercepts : tuple[float, ...]
        Per-slice ``RescaleIntercept`` values in physical slice order.
    pixel_padding_value : int | None
        Consistent DICOM ``PixelPaddingValue`` if present, else ``None``.
    padded_voxel_count : int
        Number of raw voxels matching the pixel padding criterion (unaltered in HU).
    patient_position : str | None
        DICOM ``PatientPosition`` string if consistent/present (informational only).
    slice_thickness_mm : float | None
        DICOM ``SliceThickness`` in mm if consistent across slices.
    transfer_syntax_uid : str
        DICOM ``TransferSyntaxUID`` of the loaded series.
    findings : tuple[Finding, ...]
        Non-fatal diagnostic findings recorded during validation.
    tolerance : GeometryTolerance
        Geometric tolerances used to validate the stack.
    source_files_sha256 : str
        Aggregate SHA-256 digest of the source DICOM files.
    """

    image: SpatialImage
    series: DicomSeriesSummary
    sorted_files: tuple[Path, ...]
    rescale_slopes: tuple[float, ...]
    rescale_intercepts: tuple[float, ...]
    pixel_padding_value: int | None
    padded_voxel_count: int
    patient_position: str | None
    slice_thickness_mm: float | None
    transfer_syntax_uid: str
    findings: tuple[Finding, ...]
    tolerance: GeometryTolerance
    source_files_sha256: str

    def summary(self) -> dict[str, Any]:
        """Return a sanitized geometry, intensity, and acquisition summary.

        No patient identifiers, UIDs, file paths, dates, or free-text
        descriptions are included.
        """
        geom = self.image.geometry
        arr = self.image.array
        arr64 = np.asarray(arr, dtype=np.float64)
        p01, p50, p99 = (float(v) for v in np.percentile(arr64, [1.0, 50.0, 99.0]))
        direction = geom.direction
        geom_dict = geom.to_dict()
        geom_dict["extent_mm"] = [
            float(dim * sp) for dim, sp in zip(geom.shape, geom.spacing, strict=True)
        ]
        geom_dict["direction_by_axis"] = {
            axis: [float(v) for v in direction[:, idx]] for idx, axis in enumerate(geom.axes)
        }

        return {
            "geometry": geom_dict,
            "intensity": {
                "unit": self.image.intensity_unit,
                "dtype": str(arr.dtype),
                "min": float(np.min(arr64)),
                "max": float(np.max(arr64)),
                "mean": float(np.mean(arr64)),
                "std": float(np.std(arr64, ddof=0)),
                "percentiles": {"p01": p01, "p50": p50, "p99": p99},
                "voxel_count": int(arr.size),
                "padding": {
                    "pixel_padding_value": self.pixel_padding_value,
                    "padded_voxel_count": int(self.padded_voxel_count),
                },
            },
            "acquisition": {
                "modality": self.series.modality,
                "n_slices": len(self.sorted_files),
                "rows": geom.shape[1],
                "columns": geom.shape[2],
                "transfer_syntax_uid": self.transfer_syntax_uid,
                "sop_class_name": self.series.sop_class_name,
                "patient_position": self.patient_position,
                "slice_thickness_mm": self.slice_thickness_mm,
                "rescale_slopes": sorted({float(v) for v in self.rescale_slopes}),
                "rescale_intercepts": sorted({float(v) for v in self.rescale_intercepts}),
            },
        }


def _select_ct_series(discovery: SeriesDiscovery, series: str | None) -> DicomSeriesSummary:
    if series is not None:
        return discovery.find(series)

    ct_series = discovery.ct_image_series()
    if len(ct_series) == 1:
        return ct_series[0]

    if len(ct_series) == 0:
        modalities = sorted({s.modality for s in discovery.series})
        enhanced = [
            s
            for s in discovery.series
            if s.sop_class_uid in (_ENHANCED_CT_UID, _LEGACY_CONVERTED_ENHANCED_CT_UID)
        ]
        extra = ""
        if enhanced:
            extra = (
                " Discovered Enhanced CT / Legacy Converted Enhanced CT series, "
                "which are currently unsupported."
            )
        raise SeriesSelectionError(
            "No conventional CT Image Storage series found in directory "
            f"(discovered modalities: {modalities or 'none'}).{extra}",
            candidates=tuple(s.series_key for s in discovery.series),
        )

    keys = tuple(s.series_key for s in ct_series)
    raise SeriesSelectionError(
        f"Multiple CT series found ({len(ct_series)}); pass 'series' to select one of: "
        + ", ".join(keys),
        candidates=keys,
    )


def _check_required_metadata_across_datasets(datasets: Sequence[Dataset]) -> None:
    for keyword, kind, length in _REQUIRED_METADATA_SPECS:
        missing_count = 0
        first_error: InputError | None = None
        for ds in datasets:
            try:
                if kind == "float_seq":
                    require_float_seq(ds, keyword, length)
                elif kind == "int":
                    require_int(ds, keyword)
                elif kind == "float":
                    require_float(ds, keyword)
                else:
                    require_str(ds, keyword)
            except MissingMetadataError:
                missing_count += 1
            except InputError as exc:
                if first_error is None:
                    first_error = exc
        if missing_count > 0:
            raise MissingMetadataError(keyword, n_files=missing_count)
        if first_error is not None:
            raise first_error


def _validate_single_header(ds: Dataset) -> _ValidatedSliceHeader:
    modality = require_str(ds, "Modality")
    if modality != "CT":
        raise UnsupportedInputError(f"Expected Modality 'CT', got '{modality}'.")

    sop_class = require_str(ds, "SOPClassUID")
    if sop_class in (_ENHANCED_CT_UID, _LEGACY_CONVERTED_ENHANCED_CT_UID):
        raise UnsupportedInputError(
            f"Multiframe / Enhanced CT SOP Class ({sop_class}) is not supported in v0.1."
        )
    if sop_class != CT_IMAGE_STORAGE_UID:
        raise UnsupportedInputError(
            f"Unsupported SOPClassUID '{sop_class}'; only CT Image Storage is supported."
        )

    n_frames = optional_int(ds, "NumberOfFrames")
    if n_frames is not None and n_frames != 1:
        raise UnsupportedInputError(
            f"Multiframe datasets (NumberOfFrames={n_frames}) are not supported."
        )

    ts_uid = optional_transfer_syntax_uid(ds)
    if ts_uid is None:
        raise MissingMetadataError("TransferSyntaxUID", n_files=1)
    if ts_uid not in _SUPPORTED_TRANSFER_SYNTAXES:
        raise UnsupportedInputError(
            f"Unsupported TransferSyntaxUID '{ts_uid}'. Supported syntaxes are uncompressed "
            "little-endian and RLE Lossless; compressed syntaxes require optional decoders."
        )

    samples_per_pixel = require_int(ds, "SamplesPerPixel")
    if samples_per_pixel != 1:
        raise UnsupportedInputError(
            f"Expected SamplesPerPixel=1 for grayscale CT, got {samples_per_pixel}."
        )
    photometric = require_str(ds, "PhotometricInterpretation")
    if photometric != "MONOCHROME2":
        raise UnsupportedInputError(
            f"Unsupported PhotometricInterpretation '{photometric}'; only MONOCHROME2 is supported."
        )
    bits_allocated = require_int(ds, "BitsAllocated")
    if bits_allocated != 16:
        raise UnsupportedInputError(f"Unsupported BitsAllocated={bits_allocated}; expected 16.")
    pixel_rep = require_int(ds, "PixelRepresentation")
    if pixel_rep not in (0, 1):
        raise UnsupportedInputError(
            f"Unsupported PixelRepresentation={pixel_rep}; expected 0 or 1."
        )

    if "ModalityLUTSequence" in ds:
        raise UnsupportedInputError(
            "ModalityLUTSequence is not supported; only linear RescaleSlope/Intercept is supported."
        )
    rescale_type = optional_str(ds, "RescaleType")
    if rescale_type is not None and rescale_type != "HU":
        raise UnsupportedInputError(
            f"Unsupported RescaleType '{rescale_type}'; only Hounsfield Units ('HU') are supported."
        )

    rows = require_int(ds, "Rows")
    columns = require_int(ds, "Columns")
    if rows <= 0 or columns <= 0:
        raise GeometryError(f"Rows and Columns must be positive, got ({rows}, {columns}).")

    ps = require_float_seq(ds, "PixelSpacing", 2)
    if ps[0] <= 0.0 or ps[1] <= 0.0:
        raise GeometryError(f"PixelSpacing values must be positive, got {ps}.")

    iop_seq = require_float_seq(ds, "ImageOrientationPatient", 6)
    ipp_seq = require_float_seq(ds, "ImagePositionPatient", 3)

    slope = require_float(ds, "RescaleSlope")
    if slope == 0.0:
        raise InputError("RescaleSlope must be nonzero.")
    intercept = require_float(ds, "RescaleIntercept")

    for_uid = require_str(ds, "FrameOfReferenceUID")
    sop_uid = require_str(ds, "SOPInstanceUID")

    return _ValidatedSliceHeader(
        rows=rows,
        columns=columns,
        pixel_spacing=(ps[0], ps[1]),
        iop=(iop_seq[0], iop_seq[1], iop_seq[2], iop_seq[3], iop_seq[4], iop_seq[5]),
        ipp=(ipp_seq[0], ipp_seq[1], ipp_seq[2]),
        rescale_slope=slope,
        rescale_intercept=intercept,
        frame_of_reference_uid=for_uid,
        sop_instance_uid=sop_uid,
        transfer_syntax_uid=ts_uid,
        patient_position=optional_str(ds, "PatientPosition"),
        slice_thickness_mm=optional_float(ds, "SliceThickness"),
        pixel_padding_value=optional_int(ds, "PixelPaddingValue"),
        pixel_padding_range_limit=optional_int(ds, "PixelPaddingRangeLimit"),
        instance_number=optional_int(ds, "InstanceNumber"),
    )


def _validate_ct_headers(
    datasets: Sequence[Dataset],
    tolerance: GeometryTolerance,
) -> tuple[
    list[_ValidatedSliceHeader],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.intp],
    float,
]:
    if not datasets:
        raise InputError("Cannot validate an empty CT dataset list.")

    _check_required_metadata_across_datasets(datasets)
    headers = [_validate_single_header(ds) for ds in datasets]

    sop_uids = [h.sop_instance_uid for h in headers]
    if len(set(sop_uids)) != len(sop_uids):
        raise InputError("Duplicate SOPInstanceUID detected within series (duplicate instance).")

    ref = headers[0]
    for idx, hdr in enumerate(headers[1:], start=1):
        if hdr.rows != ref.rows or hdr.columns != ref.columns:
            raise GeometryError(
                f"Inconsistent image dimensions in series: slice 0 has "
                f"({ref.rows}, {ref.columns}), slice {idx} has ({hdr.rows}, {hdr.columns})."
            )
        if not np.allclose(hdr.pixel_spacing, ref.pixel_spacing, rtol=1e-6, atol=0.0):
            raise GeometryError(
                f"Inconsistent PixelSpacing in series: {ref.pixel_spacing} vs {hdr.pixel_spacing}."
            )
        if np.max(np.abs(np.array(hdr.iop) - np.array(ref.iop))) > tolerance.orientation:
            raise GeometryError(
                "Inconsistent ImageOrientationPatient across slices in series "
                f"(exceeds tolerance {tolerance.orientation:.2e})."
            )
        if hdr.frame_of_reference_uid != ref.frame_of_reference_uid:
            raise GeometryError("Mixed FrameOfReferenceUID values across slices in series.")
        if hdr.transfer_syntax_uid != ref.transfer_syntax_uid:
            raise UnsupportedInputError(
                "Mixed TransferSyntaxUID values across slices in series are unsupported."
            )

    row_dir, col_dir = validate_orientation(ref.iop, tolerance)
    normal = slice_normal(row_dir, col_dir)
    ipps = np.array([h.ipp for h in headers], dtype=np.float64)
    order, slice_spacing, _ = sort_and_validate_positions(ipps, normal, tolerance)
    return headers, row_dir, col_dir, normal, order, slice_spacing


def _count_padded_voxels(
    raw: NDArray[Any],
    padding_value: int | None,
    range_limit: int | None,
) -> int:
    if padding_value is None:
        return 0
    if range_limit is None:
        return int(np.count_nonzero(raw == padding_value))
    lo = min(padding_value, range_limit)
    hi = max(padding_value, range_limit)
    return int(np.count_nonzero((raw >= lo) & (raw <= hi)))


def _collect_findings(
    sorted_headers: list[_ValidatedSliceHeader],
    order: NDArray[np.intp],
    row_dir: NDArray[np.float64],
    col_dir: NDArray[np.float64],
    slice_spacing: float,
    tolerance: GeometryTolerance,
    padded_voxel_count: int,
    pixel_padding_value: int | None,
) -> tuple[list[Finding], float | None, str | None]:
    findings: list[Finding] = []

    norm_err = max(
        abs(float(np.linalg.norm(row_dir)) - 1.0),
        abs(float(np.linalg.norm(col_dir)) - 1.0),
        abs(float(np.dot(row_dir, col_dir))),
    )
    if norm_err > 1e-6:
        findings.append(
            Finding(
                code="orientation_not_exactly_orthonormal",
                message=(
                    f"ImageOrientationPatient deviates from exact orthonormality by "
                    f"{norm_err:.2e} (within tolerance {tolerance.orientation:.2e})."
                ),
                severity="info",
            )
        )

    thicknesses = [h.slice_thickness_mm for h in sorted_headers]
    consistent_thickness: float | None = None
    if all(t is not None for t in thicknesses):
        unique_t = {round(float(t), 6) for t in thicknesses if t is not None}
        if len(unique_t) == 1 and thicknesses[0] is not None:
            consistent_thickness = float(thicknesses[0])
            if abs(consistent_thickness - slice_spacing) > tolerance.position_mm:
                findings.append(
                    Finding(
                        code="slice_thickness_differs_from_spacing",
                        message=(
                            f"SliceThickness ({consistent_thickness:.4f} mm) differs from "
                            f"geometric slice spacing ({slice_spacing:.4f} mm)."
                        ),
                        severity="warning",
                    )
                )
        else:
            findings.append(
                Finding(
                    code="inconsistent_slice_thickness",
                    message="SliceThickness varies across slices in the series.",
                    severity="warning",
                )
            )

    if padded_voxel_count > 0 and pixel_padding_value is not None:
        findings.append(
            Finding(
                code="pixel_padding_present",
                message=(
                    f"Found {padded_voxel_count} voxel(s) matching PixelPaddingValue="
                    f"{pixel_padding_value}; HU values and summary statistics include "
                    "padded voxels."
                ),
                severity="warning",
            )
        )

    instance_numbers = [h.instance_number for h in sorted_headers]
    if all(num is not None for num in instance_numbers):
        inst_vals = [int(num) for num in instance_numbers if num is not None]
        # Check whether physical slice order matches ascending InstanceNumber.
        if inst_vals != sorted(inst_vals):
            findings.append(
                Finding(
                    code="instance_number_order_differs",
                    message=(
                        "Physical slice order along the slice normal differs from ascending "
                        "DICOM InstanceNumber order."
                    ),
                    severity="info",
                )
            )
        unique_sorted_inst = sorted(set(inst_vals))
        if len(unique_sorted_inst) != len(inst_vals) or (
            len(unique_sorted_inst) > 1 and any(d != 1 for d in np.diff(unique_sorted_inst))
        ):
            findings.append(
                Finding(
                    code="instance_number_gaps",
                    message=(
                        "InstanceNumber values are non-consecutive or duplicated; "
                        "verify that end slices are not missing "
                        "(geometry alone cannot detect missing end slices)."
                    ),
                    severity="warning",
                )
            )

    _ = order  # kept explicit for symmetry
    positions = {h.patient_position for h in sorted_headers if h.patient_position is not None}
    patient_position = next(iter(positions)) if len(positions) == 1 else None
    return findings, consistent_thickness, patient_position


_DEFAULT_TOLERANCE = GeometryTolerance()


def load_ct_series(
    directory: str | Path,
    *,
    series: str | None = None,
    recursive: bool = False,
    tolerance: GeometryTolerance = _DEFAULT_TOLERANCE,
) -> CTSeries:
    """Discover, validate, and load a 3D DICOM CT Image Storage series into Hounsfield Units.

    Parameters
    ----------
    directory : str | pathlib.Path
        Directory containing the DICOM series.
    series : str | None, optional
        Optional ``SeriesInstanceUID`` or ``series_key`` prefix (>= 6 hex chars)
        when multiple series are present.
    recursive : bool, optional
        Whether to scan subdirectories recursively. Defaults to ``False``.
    tolerance : GeometryTolerance, optional
        Positional (mm) and orientation tolerances.

    Returns
    -------
    CTSeries
        Validated 3D CT volume in ``("slice", "row", "column")`` float32 HU order
        with LPS physical affine geometry (mm) and provenance.

    Raises
    ------
    InputError
        If the directory is invalid, unreadable files are present, or pixel decoding fails.
    SeriesSelectionError
        If zero or multiple CT series are found and ``series`` is omitted or ambiguous.
    MissingMetadataError
        If required DICOM geometry or rescale attributes are missing.
    UnsupportedInputError
        If the series uses Enhanced/multiframe CT, unsupported transfer syntax,
        non-HU ``RescaleType``, or unsupported photometric encoding.
    GeometryError
        If orientation, slice ordering, spacing uniformity, or collinearity checks fail.
    """
    discovery = discover_dicom_series(directory, recursive=recursive)

    unreadable = [(p, reason) for p, reason in discovery.skipped if reason.startswith("unreadable")]
    if unreadable:
        raise InputError(
            f"Found {len(unreadable)} unreadable file(s) during discovery "
            f"(first: {unreadable[0][0].name}, {unreadable[0][1]}); refusing partial series load."
        )

    selected = _select_ct_series(discovery, series)

    header_datasets = [read_dicom_file(path, stop_before_pixels=True) for path in selected.files]
    headers, row_dir, col_dir, normal, order, slice_spacing = _validate_ct_headers(
        header_datasets, tolerance
    )

    sorted_files = tuple(selected.files[int(idx)] for idx in order)
    sorted_headers = [headers[int(idx)] for idx in order]

    ref = sorted_headers[0]
    n_slices = len(sorted_files)
    rows = ref.rows
    cols = ref.columns
    volume = np.empty((n_slices, rows, cols), dtype=np.float32)

    pad_values = {h.pixel_padding_value for h in sorted_headers}
    consistent_pad: int | None = next(iter(pad_values)) if len(pad_values) == 1 else None
    if len(pad_values) > 1:
        # Mixed padding definitions across slices; count slice-wise against each slice's tag.
        consistent_pad = None

    padded_count = 0
    for k, (path, hdr) in enumerate(zip(sorted_files, sorted_headers, strict=True)):
        try:
            ds_full = read_dicom_file(path, stop_before_pixels=False)
            raw = ds_full.pixel_array
        except Exception as exc:
            raise InputError(f"Failed to decode pixel data from {path}: {exc}") from exc

        if raw.shape != (rows, cols):
            raise InputError(
                f"Decoded pixel array shape {raw.shape} in {path.name} does not match "
                f"header ({rows}, {cols})."
            )
        if raw.dtype not in (np.dtype("int16"), np.dtype("uint16")):
            raise UnsupportedInputError(
                f"Unsupported decoded pixel dtype {raw.dtype} in {path.name}; "
                "expected int16 or uint16."
            )

        padded_count += _count_padded_voxels(
            raw, hdr.pixel_padding_value, hdr.pixel_padding_range_limit
        )
        hu_slice = raw.astype(np.float64) * hdr.rescale_slope + hdr.rescale_intercept
        volume[k, :, :] = hu_slice.astype(np.float32)

    affine = stack_affine(
        row_dir=row_dir,
        col_dir=col_dir,
        pixel_spacing_rc=ref.pixel_spacing,
        first_ipp=np.array(sorted_headers[0].ipp, dtype=np.float64),
        slice_spacing=slice_spacing,
        normal=normal,
    )
    geometry = SpatialGeometry(
        shape=(n_slices, rows, cols),
        affine=affine,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
        frame_of_reference_uid=ref.frame_of_reference_uid,
    )

    slopes = tuple(h.rescale_slope for h in sorted_headers)
    intercepts = tuple(h.rescale_intercept for h in sorted_headers)
    findings, slice_thickness, patient_position = _collect_findings(
        sorted_headers=sorted_headers,
        order=order,
        row_dir=row_dir,
        col_dir=col_dir,
        slice_spacing=slice_spacing,
        tolerance=tolerance,
        padded_voxel_count=padded_count,
        pixel_padding_value=consistent_pad,
    )

    lineage = (
        ProcessingStep(
            name="dicom.sort_slices_by_normal_projection",
            parameters={
                "n_slices": n_slices,
                "slice_spacing_mm": float(slice_spacing),
                "position_tolerance_mm": float(tolerance.position_mm),
                "orientation_tolerance": float(tolerance.orientation),
            },
        ),
        ProcessingStep(
            name="dicom.modality_rescale",
            parameters={
                "slopes": sorted({float(s) for s in slopes}),
                "intercepts": sorted({float(b) for b in intercepts}),
                "output_unit": "HU",
                "output_dtype": "float32",
            },
        ),
    )
    image = SpatialImage(
        array=volume,
        geometry=geometry,
        intensity_unit="HU",
        lineage=lineage,
    )

    source_digest = aggregate_sha256(sha256_file(path) for path in sorted_files)
    return CTSeries(
        image=image,
        series=selected,
        sorted_files=sorted_files,
        rescale_slopes=slopes,
        rescale_intercepts=intercepts,
        pixel_padding_value=consistent_pad,
        padded_voxel_count=padded_count,
        patient_position=patient_position,
        slice_thickness_mm=slice_thickness,
        transfer_syntax_uid=ref.transfer_syntax_uid,
        findings=tuple(findings),
        tolerance=tolerance,
        source_files_sha256=source_digest,
    )


_DEFAULT_LIMITATIONS: tuple[str, ...] = (
    "Research use only; not cleared or validated for clinical diagnosis or treatment.",
    "Manifests are pseudonymous, not anonymous: anyone holding the source DICOM files "
    "can recompute the SHA-256 fingerprints.",
    "No DICOM de-identification is performed on the underlying source files.",
)


def build_case_manifest(ct: CTSeries, case: CaseRef | None = None) -> CaseManifest:
    """Build a reproducible, identifier-free :class:`CaseManifest` from a loaded CT series.

    Parameters
    ----------
    ct : CTSeries
        Loaded and validated CT series.
    case : CaseRef | None, optional
        Optional pseudonymous case reference.

    Returns
    -------
    CaseManifest
        Manifest containing input/output digests, summary geometry/intensity
        statistics, processing lineage, environment versions, findings, and limitations.
    """
    findings = list(ct.findings)
    if case is None:
        findings.append(
            Finding(
                code="no_case_id",
                message="No pseudonymous CaseRef provided; manifest is unlinked.",
                severity="warning",
            )
        )

    inputs = {
        "kind": "dicom_series",
        "modality": ct.series.modality,
        "n_files": len(ct.sorted_files),
        "source_files_sha256": ct.source_files_sha256,
        "identifiers_included": False,
    }
    outputs = {
        "image": {
            "pixel_data_sha256": sha256_array(ct.image.array),
            "summary": ct.summary(),
        }
    }
    processing = {
        "steps": [step.to_dict() for step in ct.image.lineage],
        "tolerance": ct.tolerance.to_dict(),
    }

    return CaseManifest(
        case=case,
        inputs=inputs,
        outputs=outputs,
        processing=processing,
        environment=software_environment(),
        findings=tuple(findings),
        limitations=_DEFAULT_LIMITATIONS,
    )
