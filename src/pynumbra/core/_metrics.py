# SPDX-License-Identifier: Apache-2.0
"""Internal pure-NumPy statistical primitives shared across core and analysis layers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.errors import InputError

__all__ = ["find_exact_duplicate_columns", "tie_aware_auroc"]


def tie_aware_auroc(y: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    """Compute exact tie-aware binary AUROC via the Mann-Whitney U statistic.

    Parameters
    ----------
    y : numpy.ndarray
        1D integer array containing binary labels in ``{0, 1}`` with both classes present.
    scores : numpy.ndarray
        1D finite floating-point scores aligned with ``y`` (unitless; higher ranks
        correspond to positive class ``y == 1``).

    Returns
    -------
    float
        Tie-aware Area Under the ROC Curve in ``[0.0, 1.0]``.
    """
    n_pos = int(np.count_nonzero(y == 1))
    n_neg = int(np.count_nonzero(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise InputError("Both positive (1) and negative (0) classes are required for AUROC.")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_y = y[order]

    ranks = np.empty(len(scores), dtype=np.float64)
    idx = 0
    n = len(sorted_scores)
    while idx < n:
        end = idx + 1
        while end < n and sorted_scores[end] == sorted_scores[idx]:
            end += 1
        avg_rank = 0.5 * ((idx + 1) + end)
        ranks[idx:end] = avg_rank
        idx = end

    pos_rank_sum = float(np.sum(ranks[sorted_y == 1]))
    mann_whitney_u = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(mann_whitney_u / (n_pos * n_neg))


def find_exact_duplicate_columns(
    values: NDArray[np.float64],
    feature_names: Sequence[str],
    *,
    atol: float = 1e-10,
) -> tuple[dict[str, str], tuple[tuple[str, ...], ...]]:
    """Detect exact duplicate columns while treating aligned ``NaN`` entries as equal.

    Parameters
    ----------
    values : numpy.ndarray
        2D numeric array of shape ``(n_samples, n_features)``.
    feature_names : Sequence[str]
        Feature column names aligned with axis 1 of ``values``.
    atol : float, optional
        Non-negative absolute tolerance used with ``rtol=0.0`` when comparing finite
        entries across two columns. Defaults to ``1e-10``.

    Returns
    -------
    tuple[dict[str, str], tuple[tuple[str, ...], ...]]
        Pair ``(duplicate_of, duplicate_groups)`` where ``duplicate_of`` maps each
        non-canonical duplicate column name to its first-seen canonical name and
        ``duplicate_groups`` lists each group of length ``>= 2`` in first-seen order.
    """
    raw_atol: Any = atol
    if isinstance(raw_atol, bool | np.bool_) or not isinstance(
        raw_atol, int | float | np.integer | np.floating
    ):
        raise InputError(f"atol must be a finite non-negative real scalar, got {atol!r}.")
    tol = float(raw_atol.item() if isinstance(raw_atol, np.generic) else raw_atol)
    if not math.isfinite(tol) or tol < 0.0:
        raise InputError(f"atol must be a finite non-negative real scalar, got {atol!r}.")

    arr = np.asarray(values, dtype=np.float64)
    names = tuple(feature_names)
    if arr.ndim != 2 or arr.shape[1] != len(names):
        raise InputError(
            f"values must be 2D with column count matching feature_names ({len(names)}), "
            f"got shape {arr.shape}."
        )

    duplicate_of: dict[str, str] = {}
    groups: dict[int, list[str]] = {}
    canonical_indices: list[int] = []

    for j, name in enumerate(names):
        col = arr[:, j]
        col_nan = np.isnan(col)
        col_fin = np.isfinite(col)
        matched: int | None = None
        for ci in canonical_indices:
            ref = arr[:, ci]
            both_nan = col_nan & np.isnan(ref)
            both_fin = col_fin & np.isfinite(ref)
            if bool(np.all(both_nan | both_fin)) and bool(
                np.allclose(col[both_fin], ref[both_fin], atol=tol, rtol=0.0)
            ):
                matched = ci
                break
        if matched is None:
            canonical_indices.append(j)
            groups[j] = [name]
        else:
            duplicate_of[name] = names[matched]
            groups[matched].append(name)

    dup_tuples = tuple(tuple(group) for group in groups.values() if len(group) > 1)
    return duplicate_of, dup_tuples
