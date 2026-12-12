# SPDX-License-Identifier: Apache-2.0
"""Deterministic synthetic DICOM CT phantom generator for education and testing.

The generated phantom is a geometric test object (air background, water cylinder,
and off-center bone rod) and is not anatomically realistic.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid
from pydicom.valuerep import DSfloat

from pynumbra.core.geometry import GeometryTolerance
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.imaging.dicom_discovery import CT_IMAGE_STORAGE_UID
from pynumbra.imaging.dicom_geometry import slice_normal, validate_orientation

__all__ = [
    "SyntheticCTSpec",
    "build_synthetic_ct_datasets",
    "phantom_stored_values",
    "write_synthetic_ct_series",
]

FilenameOrder = Literal["physical", "shuffled", "reversed"]


def _ds_float(value: float) -> DSfloat:
    return cast(DSfloat, DSfloat(value, auto_format=True))


@dataclass(frozen=True)
class SyntheticCTSpec:
    """Specification for a deterministic synthetic 3D CT DICOM series.

    Parameters
    ----------
    shape : tuple[int, int, int], optional
        Volume shape ``(slices, rows, columns)``. Defaults to ``(24, 48, 40)``.
    pixel_spacing : tuple[float, float], optional
        In-plane DICOM ``PixelSpacing`` ``(row_spacing_mm, col_spacing_mm)``.
        Defaults to ``(0.8, 0.6)``.
    slice_spacing : float, optional
        Slice-to-slice spacing along ``row_direction x column_direction`` in mm.
        Defaults to ``2.5``.
    origin : tuple[float, float, float], optional
        LPS world coordinates (mm) of voxel ``(0, 0, 0)``.
        Defaults to ``(-20.0, -15.0, -30.0)``.
    row_direction : tuple[float, float, float], optional
        Unit direction cosine of increasing column index (DICOM ``IOP[:3]``).
        Defaults to ``(1.0, 0.0, 0.0)``.
    column_direction : tuple[float, float, float], optional
        Unit direction cosine of increasing row index (DICOM ``IOP[3:6]``).
        Defaults to ``(0.0, 1.0, 0.0)``.
    rescale_slope : float, optional
        DICOM ``RescaleSlope``. Defaults to ``1.0``.
    rescale_intercept : float, optional
        DICOM ``RescaleIntercept``. Defaults to ``-1024.0``.
    pixel_representation : int, optional
        DICOM ``PixelRepresentation`` (``0`` unsigned, ``1`` signed int16). Defaults to ``1``.
    rescale_type : str | None, optional
        Optional DICOM ``RescaleType`` (e.g., ``"HU"`` or ``None``).
    uid_seed : int, optional
        Integer seed for deterministic UID generation. Defaults to ``0``.
    """

    shape: tuple[int, int, int] = (24, 48, 40)
    pixel_spacing: tuple[float, float] = (0.8, 0.6)
    slice_spacing: float = 2.5
    origin: tuple[float, float, float] = (-20.0, -15.0, -30.0)
    row_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)
    column_direction: tuple[float, float, float] = (0.0, 1.0, 0.0)
    rescale_slope: float = 1.0
    rescale_intercept: float = -1024.0
    pixel_representation: int = 1
    rescale_type: str | None = None
    uid_seed: int = 0

    def __post_init__(self) -> None:
        """Validate phantom geometry and rescale parameters."""
        if len(self.shape) != 3 or any(d <= 0 for d in self.shape):
            raise ContractViolationError(f"shape must contain 3 positive ints, got {self.shape}.")
        if len(self.pixel_spacing) != 2 or any(s <= 0.0 for s in self.pixel_spacing):
            raise ContractViolationError(
                f"pixel_spacing must contain 2 positive floats, got {self.pixel_spacing}."
            )
        if self.slice_spacing == 0.0:
            raise ContractViolationError("slice_spacing must be nonzero.")
        if self.rescale_slope == 0.0:
            raise ContractViolationError("rescale_slope must be nonzero.")
        if self.pixel_representation not in (0, 1):
            raise ContractViolationError("pixel_representation must be 0 or 1.")


_DEFAULT_SPEC = SyntheticCTSpec()


def phantom_stored_values(
    spec: SyntheticCTSpec = _DEFAULT_SPEC,
) -> NDArray[np.int16 | np.uint16]:
    """Generate geometric phantom stored pixel values for ``spec``.

    The phantom places an air background (-1000 HU), a central water cylinder
    (0 HU) spanning interior slices, and an off-center bone rod (+1000 HU).

    Raises
    ------
    ContractViolationError
        If the target HU values do not map to exact integer stored values under
        ``spec.rescale_slope`` and ``spec.rescale_intercept``, or overflow 16-bit storage.
    """
    n_slices, rows, cols = spec.shape
    hu = np.full((n_slices, rows, cols), -1000.0, dtype=np.float64)

    jj, ii = np.ogrid[:rows, :cols]
    cy = (rows - 1) / 2.0
    cx = (cols - 1) / 2.0
    radius_body = min(rows, cols) * 0.35
    in_body = ((jj - cy) ** 2 + (ii - cx) ** 2) <= radius_body**2

    bone_y = cy - radius_body * 0.35
    bone_x = cx + radius_body * 0.35
    radius_bone = max(2.0, min(rows, cols) * 0.08)
    in_bone = ((jj - bone_y) ** 2 + (ii - bone_x) ** 2) <= radius_bone**2

    k_start = 1 if n_slices > 4 else 0
    k_end = n_slices - 1 if n_slices > 4 else n_slices
    for k in range(k_start, k_end):
        hu[k, in_body] = 0.0
        hu[k, in_bone] = 1000.0

    raw_float = (hu - spec.rescale_intercept) / spec.rescale_slope
    rounded = np.rint(raw_float)
    if not np.allclose(raw_float, rounded, atol=1e-9, rtol=0.0):
        raise ContractViolationError(
            "Phantom HU values (-1000, 0, 1000) do not map to exact integer stored values "
            f"for slope={spec.rescale_slope}, intercept={spec.rescale_intercept}."
        )

    if spec.pixel_representation == 1:
        if np.min(rounded) < -32768 or np.max(rounded) > 32767:
            raise ContractViolationError("Phantom stored values exceed int16 range.")
        return rounded.astype(np.int16)
    if np.min(rounded) < 0 or np.max(rounded) > 65535:
        raise ContractViolationError("Phantom stored values exceed uint16 range.")
    return rounded.astype(np.uint16)


def build_synthetic_ct_datasets(
    spec: SyntheticCTSpec = _DEFAULT_SPEC,
    stored_values: NDArray[np.int16 | np.uint16] | None = None,
    *,
    slice_positions: Sequence[tuple[float, float, float]] | None = None,
) -> list[Dataset]:
    """Construct an in-memory list of deterministic synthetic DICOM CT datasets.

    Parameters
    ----------
    spec : SyntheticCTSpec, optional
        Geometry and rescale specification.
    stored_values : numpy.ndarray | None, optional
        Optional precomputed 3D array of shape ``spec.shape`` with dtype ``int16``
        or ``uint16``. Defaults to :func:`phantom_stored_values`.
    slice_positions : Sequence[tuple[float, float, float]] | None, optional
        Optional explicit per-slice ``ImagePositionPatient`` coordinates.

    Returns
    -------
    list[pydicom.dataset.Dataset]
        List of ``spec.shape[0]`` valid DICOM CT Image Storage datasets.
    """
    n_slices, rows, cols = spec.shape
    if stored_values is None:
        pixels = phantom_stored_values(spec)
    else:
        pixels = np.asarray(stored_values)
        if pixels.shape != spec.shape:
            raise ContractViolationError(
                f"stored_values shape {pixels.shape} does not match spec.shape {spec.shape}."
            )
        expected_dtype = np.dtype("int16") if spec.pixel_representation == 1 else np.dtype("uint16")
        if pixels.dtype != expected_dtype:
            raise ContractViolationError(
                f"stored_values dtype {pixels.dtype} does not match PixelRepresentation="
                f"{spec.pixel_representation} ({expected_dtype})."
            )

    iop_vals = [*spec.row_direction, *spec.column_direction]
    row_dir, col_dir = validate_orientation(iop_vals, GeometryTolerance())
    normal = slice_normal(row_dir, col_dir)
    origin_arr = np.asarray(spec.origin, dtype=np.float64)

    if slice_positions is not None and len(slice_positions) != n_slices:
        raise ContractViolationError(
            f"slice_positions length {len(slice_positions)} does not match n_slices={n_slices}."
        )

    study_uid = generate_uid(entropy_srcs=["pynumbra-synthetic", str(spec.uid_seed), "study"])
    series_uid = generate_uid(entropy_srcs=["pynumbra-synthetic", str(spec.uid_seed), "series"])
    for_uid = generate_uid(entropy_srcs=["pynumbra-synthetic", str(spec.uid_seed), "frame"])

    datasets: list[Dataset] = []
    for k in range(n_slices):
        sop_uid = generate_uid(
            entropy_srcs=["pynumbra-synthetic", str(spec.uid_seed), "sop", str(k)]
        )
        ipp = (
            np.asarray(slice_positions[k], dtype=np.float64)
            if slice_positions is not None
            else origin_arr + k * spec.slice_spacing * normal
        )

        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = UID(CT_IMAGE_STORAGE_UID)
        file_meta.MediaStorageSOPInstanceUID = UID(sop_uid)
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = UID(
            generate_uid(entropy_srcs=["pynumbra-synthetic", "impl"])
        )

        ds = Dataset()
        ds.file_meta = file_meta
        ds.SOPClassUID = UID(CT_IMAGE_STORAGE_UID)
        ds.SOPInstanceUID = UID(sop_uid)
        ds.StudyInstanceUID = UID(study_uid)
        ds.SeriesInstanceUID = UID(series_uid)
        ds.FrameOfReferenceUID = UID(for_uid)

        ds.Modality = "CT"
        ds.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        ds.PatientName = "SYNTHETIC^PHANTOM"
        ds.PatientID = "SYNTHETIC"
        ds.SeriesDescription = "PyNumbra synthetic phantom"
        ds.PatientPosition = "HFS"
        ds.InstanceNumber = k + 1

        ds.Rows = rows
        ds.Columns = cols
        ds.PixelSpacing = [_ds_float(spec.pixel_spacing[0]), _ds_float(spec.pixel_spacing[1])]
        ds.SliceThickness = _ds_float(abs(spec.slice_spacing))
        ds.ImageOrientationPatient = [_ds_float(v) for v in iop_vals]
        ds.ImagePositionPatient = [_ds_float(float(v)) for v in ipp]

        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = spec.pixel_representation
        ds.RescaleSlope = _ds_float(spec.rescale_slope)
        ds.RescaleIntercept = _ds_float(spec.rescale_intercept)
        if spec.rescale_type is not None:
            ds.RescaleType = spec.rescale_type

        ds.set_pixel_data(
            pixels[k],
            photometric_interpretation="MONOCHROME2",
            bits_stored=16,
            generate_instance_uid=False,
        )
        datasets.append(ds)

    return datasets


def write_synthetic_ct_series(
    directory: str | Path,
    spec: SyntheticCTSpec = _DEFAULT_SPEC,
    stored_values: NDArray[np.int16 | np.uint16] | None = None,
    *,
    filename_order: FilenameOrder = "shuffled",
    shuffle_seed: int = 0,
) -> list[Path]:
    """Write a deterministic synthetic DICOM CT series into an empty directory.

    Parameters
    ----------
    directory : str | pathlib.Path
        Output directory (created if missing; must be empty if it exists).
    spec : SyntheticCTSpec, optional
        Phantom geometry and rescale specification.
    stored_values : numpy.ndarray | None, optional
        Optional precomputed stored pixel volume of shape ``spec.shape``.
    filename_order : Literal["physical", "shuffled", "reversed"], optional
        Controls how output filenames map to physical slice order. Defaults to ``"shuffled"``.
    shuffle_seed : int, optional
        Random seed used when ``filename_order="shuffled"``. Defaults to ``0``.

    Returns
    -------
    list[pathlib.Path]
        Written file paths in physical slice order.

    Raises
    ------
    InputError
        If ``directory`` exists and is non-empty or is a regular file.
    """
    out_dir = Path(directory)
    if out_dir.exists():
        if not out_dir.is_dir():
            raise InputError(f"Output path exists and is not a directory: {out_dir}")
        if any(out_dir.iterdir()):
            raise InputError(f"Output directory must be empty: {out_dir}")
    else:
        out_dir.mkdir(parents=True, exist_ok=True)

    datasets = build_synthetic_ct_datasets(spec, stored_values=stored_values)
    n_slices = len(datasets)
    if filename_order == "physical":
        perm = np.arange(n_slices)
    elif filename_order == "reversed":
        perm = np.arange(n_slices - 1, -1, -1)
    elif filename_order == "shuffled":
        rng = np.random.default_rng(shuffle_seed)
        perm = rng.permutation(n_slices)
    else:
        raise ContractViolationError(f"Unsupported filename_order: {filename_order!r}.")

    written: list[Path] = []
    for k, ds in enumerate(datasets):
        target = out_dir / f"slice_{int(perm[k]):04d}.dcm"
        ds.save_as(target, enforce_file_format=True)
        written.append(target)
    return written
