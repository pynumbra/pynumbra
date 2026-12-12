# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydicom import dcmread, examples
from pydicom.dataset import Dataset

from pynumbra.imaging.synthetic import SyntheticCTSpec, build_synthetic_ct_datasets


def index_encoded_stored_values(shape: tuple[int, int, int]) -> NDArray[np.int16]:
    """Return int16 stored values ``100*k + 10*j + i`` for exact slice/pixel checks."""
    n_slices, rows, cols = shape
    k = np.arange(n_slices, dtype=np.int32)[:, None, None]
    j = np.arange(rows, dtype=np.int32)[None, :, None]
    i = np.arange(cols, dtype=np.int32)[None, None, :]
    return (100 * k + 10 * j + i).astype(np.int16)


def save_datasets(
    directory: Path,
    datasets: Sequence[Dataset],
    *,
    filename_pattern: str = "slice_{idx:04d}.dcm",
    indices: Sequence[int] | None = None,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    order = list(range(len(datasets))) if indices is None else list(indices)
    written: list[Path] = []
    for ds, file_idx in zip(datasets, order, strict=True):
        target = directory / filename_pattern.format(idx=file_idx)
        ds.save_as(target, enforce_file_format=True)
        written.append(target)
    return written


_DEFAULT_MUT_SPEC = SyntheticCTSpec(shape=(4, 6, 5))


def write_mutated_ct_series(
    directory: Path,
    spec: SyntheticCTSpec = _DEFAULT_MUT_SPEC,
    mutator: Callable[[list[Dataset]], None] | None = None,
    *,
    stored_values: NDArray[np.int16 | np.uint16] | None = None,
    slice_positions: Sequence[tuple[float, float, float]] | None = None,
) -> list[Path]:
    values = index_encoded_stored_values(spec.shape) if stored_values is None else stored_values
    datasets = build_synthetic_ct_datasets(
        spec,
        stored_values=values,
        slice_positions=slice_positions,
    )
    if mutator is not None:
        mutator(datasets)
    return save_datasets(directory, datasets)


def copy_pydicom_ct_small(directory: Path, filename: str = "ct_small.dcm") -> tuple[Path, Dataset]:
    directory.mkdir(parents=True, exist_ok=True)
    src = Path(examples.get_path("ct"))
    dst = directory / filename
    shutil.copy2(src, dst)
    ds = dcmread(dst, force=False)
    return dst, ds
