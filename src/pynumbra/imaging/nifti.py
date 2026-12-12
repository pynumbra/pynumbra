# SPDX-License-Identifier: Apache-2.0
"""Optional NIfTI-1 interchange for 3D Slicer and research pipelines (``nifti`` extra).

PyNumbra stores 3D arrays in ``("slice", "row", "column")`` order with DICOM
LPS affines (mm). NIfTI-1 stores ``(column, row, slice)`` arrays with RAS
affines (mm). Conversion transposes axes ``(2, 1, 0)``, reverses the first three
affine columns ``[2, 1, 0, 3]``, and applies ``diag(-1, -1, 1, 1)`` (LPS <-> RAS).
"""

from __future__ import annotations

import importlib
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from pynumbra.core.geometry import CoordinateSystem, SpatialGeometry
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import InputError, UnsupportedInputError

__all__ = ["load_nifti", "save_nifti"]

_LPS_RAS_FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])


def _import_nibabel() -> Any:
    try:
        return importlib.import_module("nibabel")
    except ImportError as exc:
        raise UnsupportedInputError(
            "NIfTI / 3D Slicer interchange requires the optional 'nifti' extra. "
            'Install it with `uv sync --extra nifti` or `pip install "pynumbra[nifti]"`.'
        ) from exc


def save_nifti(
    image: SpatialImage,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Atomically export a 3D :class:`SpatialImage` as NIfTI-1 (``.nii`` or ``.nii.gz``).

    Boolean masks are stored as ``uint8`` (0/1); continuous volumes are stored
    as ``float32``. Both ``sform`` and ``qform`` are written with scanner code 1
    so 3D Slicer, SimpleITK, and NiBabel agree on physical RAS/LPS geometry.

    Parameters
    ----------
    image : SpatialImage
        3D volume with ``("slice", "row", "column")`` axes.
    path : str | pathlib.Path
        Destination file path ending in ``.nii`` or ``.nii.gz``.
    overwrite : bool, optional
        Whether to overwrite an existing file. Defaults to ``False``.

    Returns
    -------
    pathlib.Path
        Path written.
    """
    target = Path(path)
    lower_name = target.name.lower()
    if not (lower_name.endswith(".nii.gz") or lower_name.endswith(".nii")):
        raise InputError(
            f"NIfTI output path must end with '.nii' or '.nii.gz', got {target.name!r}."
        )
    if target.exists():
        if target.is_dir():
            raise InputError(f"NIfTI output path is a directory: {target}")
        if not overwrite:
            raise InputError(f"NIfTI file already exists (pass overwrite=True): {target}")

    nib = _import_nibabel()
    geom_lps = image.geometry.to_coordinate_system("LPS")
    affine_ijk_lps = geom_lps.affine[:, [2, 1, 0, 3]]
    affine_ijk_ras = _LPS_RAS_FLIP @ affine_ijk_lps

    arr_kji = np.asarray(image.array)
    if arr_kji.dtype == np.dtype(np.bool_) or image.intensity_unit == "mask":
        data_ijk = np.ascontiguousarray(np.transpose(arr_kji, (2, 1, 0)), dtype=np.uint8)
    else:
        data_ijk = np.ascontiguousarray(np.transpose(arr_kji, (2, 1, 0)), dtype=np.float32)

    nii = nib.Nifti1Image(data_ijk, affine_ijk_ras)
    nii.set_sform(affine_ijk_ras, code=1)
    nii.set_qform(affine_ijk_ras, code=1)

    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = ".nii.gz" if lower_name.endswith(".nii.gz") else ".nii"
    tmp_path: Path | None = None
    try:
        fd, tmp_name = tempfile.mkstemp(
            dir=target.parent,
            prefix=f".{target.stem}.",
            suffix=suffix,
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        nib.save(nii, str(tmp_path))
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def load_nifti(
    path: str | Path,
    *,
    intensity_unit: str,
    coordinate_system: CoordinateSystem = "LPS",
) -> SpatialImage:
    """Load a 3D NIfTI-1 file into PyNumbra ``("slice", "row", "column")`` convention.

    Parameters
    ----------
    path : str | pathlib.Path
        Input ``.nii`` or ``.nii.gz`` file path.
    intensity_unit : str
        Explicit physical unit (e.g., ``"HU"``, ``"Gy"``, or ``"mask"``).
        Never guessed from filename.
    coordinate_system : Literal["LPS", "RAS"], optional
        Desired output world coordinate system. Defaults to ``"LPS"``.
    """
    src = Path(path)
    if not src.exists():
        raise InputError(f"NIfTI file does not exist: {src}")
    if not src.is_file():
        raise InputError(f"NIfTI path is not a file: {src}")

    nib = _import_nibabel()
    try:
        nii = nib.load(str(src))
        raw_ijk = np.asarray(nii.dataobj)
        affine_ijk_ras = np.asarray(nii.affine, dtype=np.float64)
    except Exception as exc:
        raise InputError(f"Failed to read NIfTI file {src.name}: {exc}") from exc

    if raw_ijk.ndim != 3:
        raise UnsupportedInputError(
            f"Expected a 3D NIfTI volume, got {raw_ijk.ndim}D with shape {raw_ijk.shape}."
        )

    affine_ijk_lps = _LPS_RAS_FLIP @ affine_ijk_ras
    affine_kji_lps = affine_ijk_lps[:, [2, 1, 0, 3]]

    data_kji = np.transpose(raw_ijk, (2, 1, 0))
    if intensity_unit == "mask":
        arr = np.ascontiguousarray(data_kji != 0, dtype=np.bool_)
    else:
        arr = np.ascontiguousarray(data_kji, dtype=np.float32)

    geom_lps = SpatialGeometry(
        shape=(int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])),
        affine=affine_kji_lps,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
    )
    geom = geom_lps.to_coordinate_system(coordinate_system)
    step = ProcessingStep(
        name="nifti.load",
        parameters={
            "intensity_unit": intensity_unit,
            "coordinate_system": coordinate_system,
            "shape": list(geom.shape),
        },
    )
    return SpatialImage(array=arr, geometry=geom, intensity_unit=intensity_unit, lineage=(step,))
