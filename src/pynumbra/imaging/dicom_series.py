# SPDX-License-Identifier: Apache-2.0
"""Validated multi-modality DICOM volume loaders (MR, PET, and CBCT).

All loaders produce 3D volumes in ``("slice", "row", "column")`` axis order
with explicit LPS physical affine geometry (mm) and honest intensity units
(never fabricating Hounsfield Units for MR or SUVs for PET).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from pydicom.dataset import Dataset

from pynumbra.artifacts.hashing import aggregate_sha256, sha256_file
from pynumbra.core.findings import Finding
from pynumbra.core.geometry import GeometryTolerance, SpatialGeometry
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
    require_float_seq,
    require_int,
    require_str,
)
from pynumbra.imaging.ct import CTSeries, load_ct_series
from pynumbra.imaging.dicom_discovery import (
    MR_IMAGE_STORAGE_UID,
    PT_IMAGE_STORAGE_UID,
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

__all__ = [
    "DicomVolumeSeries",
    "load_cbct_series",
    "load_mr_series",
    "load_pet_series",
]

_DEFAULT_TOLERANCE = GeometryTolerance()
_ENHANCED_MR_UID = "1.2.840.10008.5.1.4.1.1.4.1"
_ENHANCED_PET_UID = "1.2.840.10008.5.1.4.1.1.130"

_SUPPORTED_TRANSFER_SYNTAXES: frozenset[str] = frozenset(
    {
        "1.2.840.10008.1.2",
        "1.2.840.10008.1.2.1",
        "1.2.840.10008.1.2.1.99",
        "1.2.840.10008.1.2.5",
    }
)


@dataclass(frozen=True)
class _SliceHeader:
    rows: int
    columns: int
    pixel_spacing: tuple[float, float]
    iop: tuple[float, float, float, float, float, float]
    ipp: tuple[float, float, float]
    rescale_slope: float | None
    rescale_intercept: float | None
    frame_of_reference_uid: str
    sop_instance_uid: str
    transfer_syntax_uid: str
    patient_position: str | None
    slice_thickness_mm: float | None
    units: str | None


@dataclass(frozen=True, eq=False)
class DicomVolumeSeries:
    """Loaded and geometrically validated 3D non-CT DICOM volume (e.g., MR or PET).

    Parameters
    ----------
    modality : str
        DICOM modality code (``"MR"`` or ``"PT"``).
    image : SpatialImage
        3D float32 volume in ``("slice", "row", "column")`` axis order with
        LPS affine geometry (mm) and honest intensity units.
    series : DicomSeriesSummary
        Discovery summary for the loaded series.
    sorted_files : tuple[pathlib.Path, ...]
        Source DICOM file paths ordered by ascending physical slice projection.
    patient_position : str | None
        Optional DICOM ``PatientPosition`` string.
    slice_thickness_mm : float | None
        Consistent DICOM ``SliceThickness`` in mm if present.
    transfer_syntax_uid : str
        DICOM ``TransferSyntaxUID`` of the loaded series.
    acquisition_metadata : Mapping[str, Any]
        Sanitized non-identifying acquisition parameters (e.g., ``echo_time_ms``).
    findings : tuple[Finding, ...]
        Non-fatal diagnostic findings recorded during validation.
    tolerance : GeometryTolerance
        Geometric tolerances used to validate the stack.
    source_files_sha256 : str
        Aggregate SHA-256 digest of the source DICOM files.
    """

    modality: str
    image: SpatialImage
    series: DicomSeriesSummary
    sorted_files: tuple[Path, ...]
    patient_position: str | None
    slice_thickness_mm: float | None
    transfer_syntax_uid: str
    acquisition_metadata: Mapping[str, Any]
    findings: tuple[Finding, ...]
    tolerance: GeometryTolerance
    source_files_sha256: str

    def __post_init__(self) -> None:
        """Freeze acquisition metadata mapping."""
        object.__setattr__(
            self, "acquisition_metadata", MappingProxyType(dict(self.acquisition_metadata))
        )

    def summary(self) -> dict[str, Any]:
        """Return a sanitized geometry, intensity, and acquisition summary (no PHI/UIDs)."""
        geom = self.image.geometry
        arr64 = np.asarray(self.image.array, dtype=np.float64)
        p01, p50, p99 = (float(v) for v in np.percentile(arr64, [1.0, 50.0, 99.0]))
        return {
            "modality": self.modality,
            "intensity_unit": self.image.intensity_unit,
            "geometry": geom.to_dict(),
            "intensity_summary": {
                "min": float(np.min(arr64)),
                "p01": p01,
                "median": p50,
                "p99": p99,
                "max": float(np.max(arr64)),
            },
            "acquisition_metadata": dict(sorted(self.acquisition_metadata.items())),
            "findings": [f.to_dict() for f in self.findings],
        }


def _select_series_by_modality(
    discovery: SeriesDiscovery,
    *,
    expected_modality: Literal["MR", "PT"],
    expected_sop: str,
    enhanced_sop: str,
    selector: str | None,
) -> DicomSeriesSummary:
    if selector is not None:
        selected = discovery.find(selector)
        if selected.sop_class_uid == enhanced_sop:
            raise UnsupportedInputError(
                f"Multiframe / Enhanced {expected_modality} SOP Class ({selected.sop_class_uid}) "
                "is not supported."
            )
        if selected.modality != expected_modality:
            raise UnsupportedInputError(
                f"Selected series has Modality='{selected.modality}', "
                f"expected '{expected_modality}'."
            )
        if selected.sop_class_uid != expected_sop:
            raise UnsupportedInputError(
                f"Unsupported SOPClassUID '{selected.sop_class_uid}' "
                f"for {expected_modality} loader."
            )
        return selected

    candidates = [
        item
        for item in discovery.series
        if item.modality == expected_modality and item.sop_class_uid == expected_sop
    ]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        enhanced = [
            item
            for item in discovery.series
            if item.modality == expected_modality and item.sop_class_uid == enhanced_sop
        ]
        if enhanced:
            raise UnsupportedInputError(
                f"Multiframe / Enhanced {expected_modality} SOP Class "
                f"({enhanced[0].sop_class_uid}) is not supported."
            )
        found_mods = sorted({item.modality for item in discovery.series})
        raise SeriesSelectionError(
            f"No {expected_modality} Image Storage series found in directory "
            f"(discovered modalities: {found_mods}).",
            candidates=tuple(item.series_key for item in discovery.series),
        )

    keys = tuple(s.series_key for s in candidates)
    raise SeriesSelectionError(
        f"Multiple {expected_modality} series found ({len(candidates)}); pass 'series' to select: "
        + ", ".join(keys),
        candidates=keys,
    )


def _validate_volume_header(
    ds: Dataset,
    *,
    expected_modality: Literal["MR", "PT"],
    expected_sop: str,
    enhanced_sop: str,
) -> _SliceHeader:
    modality = require_str(ds, "Modality")
    if modality != expected_modality:
        raise UnsupportedInputError(f"Expected Modality '{expected_modality}', got '{modality}'.")

    sop_class = require_str(ds, "SOPClassUID")
    if sop_class == enhanced_sop:
        raise UnsupportedInputError(
            f"Multiframe / Enhanced {expected_modality} SOP Class ({sop_class}) is not supported."
        )
    if sop_class != expected_sop:
        raise UnsupportedInputError(
            f"Unsupported SOPClassUID '{sop_class}' for {expected_modality} loader."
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
            f"Unsupported TransferSyntaxUID '{ts_uid}'; compressed syntaxes require external "
            "decoders."
        )

    samples_per_pixel = require_int(ds, "SamplesPerPixel")
    if samples_per_pixel != 1:
        raise UnsupportedInputError(
            f"Expected SamplesPerPixel=1 for grayscale {expected_modality}, "
            f"got {samples_per_pixel}."
        )
    photometric = require_str(ds, "PhotometricInterpretation")
    if photometric != "MONOCHROME2":
        raise UnsupportedInputError(
            f"Unsupported PhotometricInterpretation '{photometric}'; only MONOCHROME2 is supported."
        )
    bits_allocated = require_int(ds, "BitsAllocated")
    if bits_allocated != 16:
        raise UnsupportedInputError(f"Unsupported BitsAllocated={bits_allocated}; expected 16.")

    rows = require_int(ds, "Rows")
    columns = require_int(ds, "Columns")
    if rows <= 0 or columns <= 0:
        raise GeometryError(f"Rows and Columns must be positive, got ({rows}, {columns}).")

    ps = require_float_seq(ds, "PixelSpacing", 2)
    if ps[0] <= 0.0 or ps[1] <= 0.0:
        raise GeometryError(f"PixelSpacing values must be positive, got {ps}.")

    iop_seq = require_float_seq(ds, "ImageOrientationPatient", 6)
    ipp_seq = require_float_seq(ds, "ImagePositionPatient", 3)

    slope = optional_float(ds, "RescaleSlope")
    if slope == 0.0:
        raise InputError("RescaleSlope must be nonzero when present.")
    intercept = optional_float(ds, "RescaleIntercept")
    for_uid = require_str(ds, "FrameOfReferenceUID")
    sop_uid = require_str(ds, "SOPInstanceUID")

    return _SliceHeader(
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
        units=optional_str(ds, "Units"),
    )


def _load_volume_series(
    directory: str | Path,
    *,
    expected_modality: Literal["MR", "PT"],
    expected_sop: str,
    enhanced_sop: str,
    series: str | None,
    recursive: bool,
    tolerance: GeometryTolerance,
) -> DicomVolumeSeries:
    discovery = discover_dicom_series(directory, recursive=recursive)
    unreadable = [(p, reason) for p, reason in discovery.skipped if reason.startswith("unreadable")]
    if unreadable:
        raise InputError(
            f"Found {len(unreadable)} unreadable file(s) during discovery "
            f"(first: {unreadable[0][0].name}, {unreadable[0][1]}); refusing partial load."
        )

    selected = _select_series_by_modality(
        discovery,
        expected_modality=expected_modality,
        expected_sop=expected_sop,
        enhanced_sop=enhanced_sop,
        selector=series,
    )
    header_ds = [read_dicom_file(path, stop_before_pixels=True) for path in selected.files]
    headers = [
        _validate_volume_header(
            ds,
            expected_modality=expected_modality,
            expected_sop=expected_sop,
            enhanced_sop=enhanced_sop,
        )
        for ds in header_ds
    ]

    if len({h.sop_instance_uid for h in headers}) != len(headers):
        raise InputError("Duplicate SOPInstanceUID detected within series.")

    ref = headers[0]
    for idx, hdr in enumerate(headers[1:], start=1):
        if hdr.rows != ref.rows or hdr.columns != ref.columns:
            raise GeometryError(
                f"Inconsistent image dimensions: slice 0 ({ref.rows}, {ref.columns}) vs "
                f"slice {idx} ({hdr.rows}, {hdr.columns})."
            )
        if not np.allclose(hdr.pixel_spacing, ref.pixel_spacing, rtol=1e-6, atol=0.0):
            raise GeometryError(
                f"Inconsistent PixelSpacing: {ref.pixel_spacing} vs {hdr.pixel_spacing}."
            )
        if np.max(np.abs(np.array(hdr.iop) - np.array(ref.iop))) > tolerance.orientation:
            raise GeometryError("Inconsistent ImageOrientationPatient across slices.")
        if hdr.frame_of_reference_uid != ref.frame_of_reference_uid:
            raise GeometryError("Mixed FrameOfReferenceUID values across slices.")
        if hdr.transfer_syntax_uid != ref.transfer_syntax_uid:
            raise UnsupportedInputError("Mixed TransferSyntaxUID values across slices.")

    row_dir, col_dir = validate_orientation(ref.iop, tolerance)
    normal = slice_normal(row_dir, col_dir)
    ipps = np.array([h.ipp for h in headers], dtype=np.float64)
    order, slice_spacing, _ = sort_and_validate_positions(ipps, normal, tolerance)

    sorted_files = tuple(selected.files[int(i)] for i in order)
    sorted_headers = [headers[int(i)] for i in order]
    volume = np.empty((len(sorted_files), ref.rows, ref.columns), dtype=np.float32)

    rescale_applied = False
    for k, (path, hdr) in enumerate(zip(sorted_files, sorted_headers, strict=True)):
        try:
            ds_full = read_dicom_file(path, stop_before_pixels=False)
            raw = ds_full.pixel_array
        except Exception as exc:
            raise InputError(f"Failed to decode pixel data from {path}: {exc}") from exc
        if raw.shape != (ref.rows, ref.columns):
            raise InputError(
                f"Decoded pixel array shape {raw.shape} in {path.name} does not match "
                f"({ref.rows}, {ref.columns})."
            )
        arr64 = raw.astype(np.float64)
        if hdr.rescale_slope is not None or hdr.rescale_intercept is not None:
            slope = 1.0 if hdr.rescale_slope is None else hdr.rescale_slope
            intercept = 0.0 if hdr.rescale_intercept is None else hdr.rescale_intercept
            arr64 = arr64 * slope + intercept
            rescale_applied = True
        volume[k, :, :] = arr64.astype(np.float32)

    affine = stack_affine(
        row_dir=row_dir,
        col_dir=col_dir,
        pixel_spacing_rc=ref.pixel_spacing,
        first_ipp=np.array(sorted_headers[0].ipp, dtype=np.float64),
        slice_spacing=slice_spacing,
        normal=normal,
    )
    geometry = SpatialGeometry(
        shape=(len(sorted_files), ref.rows, ref.columns),
        affine=affine,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
        frame_of_reference_uid=ref.frame_of_reference_uid,
    )

    findings: list[Finding] = []
    if expected_modality == "MR":
        intensity_unit = "MR_signal"
        findings.append(
            Finding(
                code="mr_arbitrary_intensity_units",
                severity="info",
                message=(
                    "MR intensities are non-quantitative arbitrary signal units "
                    "(never Hounsfield Units); normalize per protocol before modeling."
                ),
            )
        )
        rep_ds = header_ds[int(order[0])]
        acq_meta: dict[str, Any] = {}
        for tag, key in (
            ("EchoTime", "echo_time_ms"),
            ("RepetitionTime", "repetition_time_ms"),
            ("MagneticFieldStrength", "magnetic_field_strength_t"),
        ):
            val = optional_float(rep_ds, tag)
            if val is not None:
                acq_meta[key] = val
        seq_val = optional_str(rep_ds, "ScanningSequence")
        if seq_val is not None:
            acq_meta["scanning_sequence"] = seq_val
    else:
        units_vals = {h.units for h in sorted_headers if h.units is not None}
        if len(units_vals) == 1:
            raw_unit = next(iter(units_vals))
            intensity_unit = f"PET_{raw_unit}"
        else:
            intensity_unit = "PET_signal"
            findings.append(
                Finding(
                    code="pet_units_missing_or_mixed",
                    severity="warning",
                    message=(
                        "DICOM Units tag missing or inconsistent; SUV conversion is not inferred."
                    ),
                )
            )
        acq_meta = {"dicom_units": sorted(units_vals)[0] if len(units_vals) == 1 else None}

    thickness_vals = {
        h.slice_thickness_mm for h in sorted_headers if h.slice_thickness_mm is not None
    }
    slice_thickness = next(iter(thickness_vals)) if len(thickness_vals) == 1 else None
    pos_vals = {h.patient_position for h in sorted_headers if h.patient_position is not None}
    patient_position = next(iter(pos_vals)) if len(pos_vals) == 1 else None

    lineage = (
        ProcessingStep(
            name="dicom.sort_slices_by_normal_projection",
            parameters={
                "modality": expected_modality,
                "n_slices": len(sorted_files),
                "slice_spacing_mm": float(slice_spacing),
            },
        ),
        ProcessingStep(
            name="dicom.intensity_ingest",
            parameters={
                "rescale_applied": rescale_applied,
                "output_unit": intensity_unit,
                "output_dtype": "float32",
            },
        ),
    )
    image = SpatialImage(
        array=volume,
        geometry=geometry,
        intensity_unit=intensity_unit,
        lineage=lineage,
    )
    source_digest = aggregate_sha256(sha256_file(path) for path in sorted_files)
    return DicomVolumeSeries(
        modality=expected_modality,
        image=image,
        series=selected,
        sorted_files=sorted_files,
        patient_position=patient_position,
        slice_thickness_mm=slice_thickness,
        transfer_syntax_uid=ref.transfer_syntax_uid,
        acquisition_metadata=acq_meta,
        findings=tuple(findings),
        tolerance=tolerance,
        source_files_sha256=source_digest,
    )


def load_mr_series(
    directory: str | Path,
    *,
    series: str | None = None,
    recursive: bool = False,
    tolerance: GeometryTolerance = _DEFAULT_TOLERANCE,
) -> DicomVolumeSeries:
    """Load and validate a 3D DICOM MR Image Storage series in LPS coordinates."""
    return _load_volume_series(
        directory,
        expected_modality="MR",
        expected_sop=MR_IMAGE_STORAGE_UID,
        enhanced_sop=_ENHANCED_MR_UID,
        series=series,
        recursive=recursive,
        tolerance=tolerance,
    )


def load_pet_series(
    directory: str | Path,
    *,
    series: str | None = None,
    recursive: bool = False,
    tolerance: GeometryTolerance = _DEFAULT_TOLERANCE,
) -> DicomVolumeSeries:
    """Load and validate a 3D DICOM PET Image Storage series in LPS coordinates."""
    return _load_volume_series(
        directory,
        expected_modality="PT",
        expected_sop=PT_IMAGE_STORAGE_UID,
        enhanced_sop=_ENHANCED_PET_UID,
        series=series,
        recursive=recursive,
        tolerance=tolerance,
    )


def load_cbct_series(
    directory: str | Path,
    *,
    series: str | None = None,
    recursive: bool = False,
    tolerance: GeometryTolerance = _DEFAULT_TOLERANCE,
) -> CTSeries:
    """Load a cone-beam CT (CBCT) DICOM CT stack with an explicit HU-drift caveat."""
    ct = load_ct_series(directory, series=series, recursive=recursive, tolerance=tolerance)
    caveat = Finding(
        code="cbct_hu_calibration_caveat",
        severity="warning",
        message=(
            "CBCT Hounsfield Units exhibit scatter/truncation drift relative to fan-beam "
            "planning CT; verify HU stability before direct dose calculation or radiomics."
        ),
    )
    return CTSeries(
        image=ct.image,
        series=ct.series,
        sorted_files=ct.sorted_files,
        rescale_slopes=ct.rescale_slopes,
        rescale_intercepts=ct.rescale_intercepts,
        pixel_padding_value=ct.pixel_padding_value,
        padded_voxel_count=ct.padded_voxel_count,
        patient_position=ct.patient_position,
        slice_thickness_mm=ct.slice_thickness_mm,
        transfer_syntax_uid=ct.transfer_syntax_uid,
        findings=(*ct.findings, caveat),
        tolerance=ct.tolerance,
        source_files_sha256=ct.source_files_sha256,
    )
