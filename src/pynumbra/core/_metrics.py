# SPDX-License-Identifier: Apache-2.0
"""Internal pure-NumPy statistical primitives shared across core and analysis layers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.errors import InputError

__all__ = [
    "PairedAurocDiffResult",
    "PairedBrierDiffResult",
    "benjamini_hochberg_fdr",
    "binary_predictive_entropy",
    "brier_score",
    "clip_probabilities",
    "compute_binned_calibration",
    "draw_bootstrap_indices",
    "find_exact_duplicate_columns",
    "fit_calibration_intercept",
    "fit_logistic_recalibration_2d",
    "fit_temperature_scaling",
    "icc_absolute_agreement",
    "kruskal_wallis_eta_squared",
    "label_stratified_site_rank_eta_squared",
    "logit",
    "mann_whitney_u_two_sided_pvalue",
    "min_point_set_distance",
    "paired_bootstrap_auroc_diff",
    "paired_bootstrap_brier_diff",
    "point_set_nearest_distances",
    "prepare_bootstrap_clusters",
    "sigmoid",
    "spearman_rank_correlation",
    "step_auprc",
    "stratified_mann_whitney_pvalue",
    "tie_aware_auroc",
    "validate_nonempty_str_1d",
]


def _validate_point_set(points: Any, name: str) -> NDArray[np.float64]:
    """Validate a non-empty finite ``(N, 3)`` point array in millimeters."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0:
        raise InputError(f"{name} must be a non-empty (N, 3) point array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise InputError(f"{name} must contain only finite coordinates.")
    return arr


def point_set_nearest_distances(
    points_a: Any,
    points_b: Any,
    *,
    chunk_size: int = 512,
) -> NDArray[np.float64]:
    """Compute exact Euclidean distance from each point in ``points_a`` to ``points_b``.

    Pure-NumPy chunked implementation with bounded memory (``chunk_size`` blocks
    over both point sets). Distances are in the same unit as the coordinates (mm
    for PyNumbra world coordinates).

    Parameters
    ----------
    points_a : array_like
        Non-empty finite point array with shape ``(N, 3)``.
    points_b : array_like
        Non-empty finite point array with shape ``(M, 3)``.
    chunk_size : int, optional
        Positive block size limiting the pairwise temporary matrix to
        ``chunk_size ** 2`` float64 entries. Defaults to ``512``.

    Returns
    -------
    numpy.ndarray
        Float64 array of shape ``(N,)`` with the minimum Euclidean distance from
        each point in ``points_a`` to the nearest point in ``points_b``.
    """
    a = _validate_point_set(points_a, "points_a")
    b = _validate_point_set(points_b, "points_b")
    if isinstance(chunk_size, bool | np.bool_) or type(chunk_size) is not int or chunk_size < 1:
        raise InputError(f"chunk_size must be a positive integer, got {chunk_size!r}.")

    anchor = a[0].copy()
    a_shifted = a - anchor
    b_shifted = b - anchor
    b_sq = np.sum(b_shifted * b_shifted, axis=1)
    n_a = a_shifted.shape[0]
    n_b = b_shifted.shape[0]
    out = np.empty(n_a, dtype=np.float64)

    for i_start in range(0, n_a, chunk_size):
        i_end = min(i_start + chunk_size, n_a)
        a_chunk = a_shifted[i_start:i_end]
        a_sq = np.sum(a_chunk * a_chunk, axis=1)
        best_sq = np.full(i_end - i_start, math.inf, dtype=np.float64)
        for j_start in range(0, n_b, chunk_size):
            j_end = min(j_start + chunk_size, n_b)
            b_chunk = b_shifted[j_start:j_end]
            sq = np.maximum(
                0.0,
                a_sq[:, None] + b_sq[j_start:j_end][None, :] - 2.0 * (a_chunk @ b_chunk.T),
            )
            best_sq = np.minimum(best_sq, np.min(sq, axis=1))
        out[i_start:i_end] = np.sqrt(best_sq)
    return out


def min_point_set_distance(
    points_a: Any,
    points_b: Any,
    *,
    chunk_size: int = 512,
) -> float:
    """Compute the exact minimum Euclidean distance between two 3D point sets.

    Parameters
    ----------
    points_a : array_like
        Non-empty finite point array with shape ``(N, 3)`` in mm.
    points_b : array_like
        Non-empty finite point array with shape ``(M, 3)`` in mm.
    chunk_size : int, optional
        Positive block size limiting temporary pairwise memory. Defaults to ``512``.

    Returns
    -------
    float
        Minimum Euclidean distance in mm (``0.0`` when the sets coincide).
    """
    a = _validate_point_set(points_a, "points_a")
    b = _validate_point_set(points_b, "points_b")
    if isinstance(chunk_size, bool | np.bool_) or type(chunk_size) is not int or chunk_size < 1:
        raise InputError(f"chunk_size must be a positive integer, got {chunk_size!r}.")

    anchor = a[0].copy()
    a_shifted = a - anchor
    b_shifted = b - anchor
    b_sq = np.sum(b_shifted * b_shifted, axis=1)
    n_a = a_shifted.shape[0]
    n_b = b_shifted.shape[0]
    best_sq = math.inf

    for i_start in range(0, n_a, chunk_size):
        i_end = min(i_start + chunk_size, n_a)
        a_chunk = a_shifted[i_start:i_end]
        a_sq = np.sum(a_chunk * a_chunk, axis=1)
        for j_start in range(0, n_b, chunk_size):
            j_end = min(j_start + chunk_size, n_b)
            b_chunk = b_shifted[j_start:j_end]
            sq = np.maximum(
                0.0,
                a_sq[:, None] + b_sq[j_start:j_end][None, :] - 2.0 * (a_chunk @ b_chunk.T),
            )
            block_min = float(np.min(sq))
            if block_min < best_sq:
                best_sq = block_min
            if best_sq <= 0.0:
                return 0.0
    return float(math.sqrt(best_sq))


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


def step_auprc(y: NDArray[np.int64], scores: NDArray[np.float64]) -> float:
    """Compute exact step-function Average Precision (area under the PR curve).

    Sorts samples in descending score order and accumulates
    ``sum((recall_k - recall_{k-1}) * precision_k)`` at each distinct score
    threshold so tied scores share a single step.

    Parameters
    ----------
    y : numpy.ndarray
        1D integer array containing binary labels in ``{0, 1}`` with both classes present.
    scores : numpy.ndarray
        1D finite floating-point scores aligned with ``y`` (unitless; higher scores
        correspond to positive class ``y == 1``).

    Returns
    -------
    float
        Step-function Average Precision in ``[0.0, 1.0]``.
    """
    n_pos = int(np.count_nonzero(y == 1))
    n_neg = int(np.count_nonzero(y == 0))
    if n_pos == 0 or n_neg == 0:
        raise InputError("Both positive (1) and negative (0) classes are required for AUPRC.")

    desc = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[desc]
    sorted_y = y[desc]

    tp_cum = np.cumsum(sorted_y == 1, dtype=np.float64)
    distinct_mask = np.r_[np.diff(sorted_scores) != 0.0, True]
    threshold_idx = np.nonzero(distinct_mask)[0]

    tps = tp_cum[threshold_idx]
    fps = (threshold_idx + 1).astype(np.float64) - tps
    precisions = tps / (tps + fps)
    recalls = tps / float(n_pos)

    recall_prev = np.r_[0.0, recalls[:-1]]
    return float(np.sum((recalls - recall_prev) * precisions))


def _validate_unit_probs_1d(
    values: Any,
    name: str,
    *,
    expected_len: int | None = None,
) -> NDArray[np.float64]:
    """Validate a non-empty 1D numeric probability array strictly in ``[0.0, 1.0]``."""
    arr = _validate_numeric_1d(values, name, allow_nan=False, allow_empty=False)
    if expected_len is not None and arr.size != expected_len:
        raise InputError(f"{name} length ({arr.size}) must match y_true length ({expected_len}).")
    if bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0)):
        raise InputError(f"{name} must contain finite probabilities in [0.0, 1.0].")
    return arr


def brier_score(
    y_true: NDArray[Any] | Sequence[int] | Sequence[bool],
    probs: NDArray[Any] | Sequence[float],
) -> float:
    """Compute binary Brier score (mean squared probability error).

    Validates binary ``{0, 1}`` labels and finite numeric probabilities strictly
    within ``[0.0, 1.0]`` (booleans, strings, ``NaN``, and ``±inf`` in ``probs``
    raise :class:`~pynumbra.errors.InputError`). Single-class cohorts are valid.

    Parameters
    ----------
    y_true : array_like
        1D binary labels in ``{0, 1}`` (or ``bool``).
    probs : array_like
        1D finite numeric predicted probabilities in ``[0.0, 1.0]`` aligned
        with ``y_true`` (unitless).

    Returns
    -------
    float
        Mean squared error ``mean((probs - y_true) ** 2)`` in ``[0.0, 1.0]``.
    """
    y = _validate_binary_labels_1d(y_true, name="y_true", require_both_classes=False)
    p = _validate_unit_probs_1d(probs, "probs", expected_len=int(y.size))
    diff = p - y.astype(np.float64)
    return float(np.mean(diff * diff))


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


def clip_probabilities(
    probabilities: NDArray[Any] | Sequence[float],
    *,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """Validate 1D probabilities in ``[0, 1]`` and clip symmetrically to ``[eps, 1 - eps]``.

    Parameters
    ----------
    probabilities : array_like
        Non-empty 1D numeric array of finite probabilities in ``[0.0, 1.0]``
        (booleans are rejected).
    eps : float, optional
        Symmetrical open-interval clipping bound strictly in ``(0.0, 0.5)``.
        Defaults to ``1e-6``.

    Returns
    -------
    numpy.ndarray
        1D ``float64`` array clipped to ``[eps, 1.0 - eps]``.
    """
    raw_eps: Any = eps
    if isinstance(raw_eps, bool | np.bool_) or not isinstance(
        raw_eps, int | float | np.integer | np.floating
    ):
        raise InputError(f"eps must be a finite scalar in (0.0, 0.5), got {eps!r}.")
    eps_val = float(raw_eps.item() if isinstance(raw_eps, np.generic) else raw_eps)
    if not math.isfinite(eps_val) or not (0.0 < eps_val < 0.5):
        raise InputError(f"eps must be a finite scalar in (0.0, 0.5), got {eps!r}.")

    raw = np.asarray(probabilities)
    if np.issubdtype(raw.dtype, np.bool_):
        raise InputError("probabilities must contain numeric values in [0, 1], not booleans.")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"probabilities must be numeric: {exc}") from exc

    if arr.ndim != 1 or arr.size == 0:
        raise InputError("probabilities must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)) or bool(np.any(arr < 0.0)) or bool(np.any(arr > 1.0)):
        raise InputError("probabilities must be finite values in [0, 1].")
    return np.asarray(np.clip(arr, eps_val, 1.0 - eps_val), dtype=np.float64)


def sigmoid(z: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute numerically stable elementwise logistic sigmoid."""
    z_clipped = np.clip(z, -500.0, 500.0)
    return np.asarray(1.0 / (1.0 + np.exp(-z_clipped)), dtype=np.float64)


def logit(p: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute elementwise log-odds ``log(p / (1 - p))`` for ``p`` in ``(0, 1)``."""
    return np.asarray(np.log(p / (1.0 - p)), dtype=np.float64)


def binary_predictive_entropy(
    probabilities: NDArray[Any] | Sequence[float],
    *,
    eps: float = 1e-12,
) -> NDArray[np.float64]:
    """Compute binary Shannon predictive entropy in nats for ``p`` in ``[0, 1]``.

    Parameters
    ----------
    probabilities : array_like
        Non-empty 1D array of finite probabilities in ``[0.0, 1.0]``.
    eps : float, optional
        Numerical stability clipping bound strictly in ``(0.0, 0.5)``. Defaults to ``1e-12``.

    Returns
    -------
    numpy.ndarray
        1D ``float64`` entropy array in nats (bounded in ``[0, ln(2)]``).
    """
    p = clip_probabilities(probabilities, eps=eps)
    return np.asarray(-(p * np.log(p) + (1.0 - p) * np.log(1.0 - p)), dtype=np.float64)


def fit_calibration_intercept(
    y_true: NDArray[np.int64],
    logits: NDArray[np.float64],
    *,
    max_iter: int = 50,
    tol: float = 1e-10,
) -> float:
    """Fit calibration-in-the-large (CITL) intercept with fixed slope ``1.0``.

    Solves ``sum(sigmoid(a + logits)) == sum(y_true)`` using damped Newton-Raphson
    with a bracketed bisection fallback on ``[-30.0, 30.0]``.

    Parameters
    ----------
    y_true : numpy.ndarray
        1D binary target labels in ``{0, 1}``.
    logits : numpy.ndarray
        1D finite model log-odds aligned with ``y_true``.
    max_iter : int, optional
        Maximum Newton iterations before bisection fallback. Defaults to ``50``.
    tol : float, optional
        Gradient/step convergence tolerance. Defaults to ``1e-10``.

    Returns
    -------
    float
        Estimated intercept ``a``, or ``NaN`` when only one class is present.
    """
    y = np.asarray(y_true, dtype=np.float64)
    eta = np.asarray(logits, dtype=np.float64)
    target = float(np.sum(y))
    if target <= 0.0 or target >= float(y.size):
        return float("nan")

    intercept = 0.0
    for _ in range(max_iter):
        p = sigmoid(intercept + eta)
        grad = float(np.sum(p) - target)
        if abs(grad) < tol:
            return float(intercept)
        hess = float(np.sum(p * (1.0 - p)))
        if hess <= 1e-12:
            break
        step = float(np.clip(grad / hess, -5.0, 5.0))
        intercept -= step
        if abs(step) < tol:
            return float(intercept)

    lo = -30.0
    hi = 30.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if float(np.sum(sigmoid(mid + eta))) < target:
            lo = mid
        else:
            hi = mid
    return float(0.5 * (lo + hi))


def fit_logistic_recalibration_2d(
    y_true: NDArray[np.int64],
    logits: NDArray[np.float64],
    *,
    l2_penalty: float = 1e-8,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> tuple[float, float, bool]:
    """Fit ``P(y = 1) = sigmoid(a + b * logits)`` via damped Newton-Raphson.

    Applies a minimal ``l2_penalty`` on the slope coefficient solely to protect
    against a numerically singular Hessian under quasi-complete separation.

    Parameters
    ----------
    y_true : numpy.ndarray
        1D binary target labels in ``{0, 1}``.
    logits : numpy.ndarray
        1D finite model log-odds aligned with ``y_true``.
    l2_penalty : float, optional
        Tiny L2 penalty on slope ``b``. Defaults to ``1e-8``.
    max_iter : int, optional
        Maximum Newton iterations. Defaults to ``100``.
    tol : float, optional
        Infinity-norm gradient/step convergence tolerance. Defaults to ``1e-9``.

    Returns
    -------
    tuple[float, float, bool]
        Tuple ``(intercept, slope, converged)``, or ``(nan, nan, False)`` when only
        one class is present or ``logits`` is constant.
    """
    y = np.asarray(y_true, dtype=np.float64)
    eta = np.asarray(logits, dtype=np.float64)
    if np.unique(y).size < 2 or float(np.std(eta)) <= 1e-12:
        return float("nan"), float("nan"), False

    design = np.column_stack([np.ones(eta.size, dtype=np.float64), eta])
    theta = np.array([0.0, 1.0], dtype=np.float64)
    reg = np.diag([0.0, l2_penalty])

    def _nll(params: NDArray[np.float64]) -> float:
        z = design @ params
        loss = np.sum(np.logaddexp(0.0, z) - y * z)
        return float(loss + 0.5 * l2_penalty * params[1] * params[1])

    converged = False
    for _ in range(max_iter):
        z = design @ theta
        p = sigmoid(z)
        weights = np.clip(p * (1.0 - p), 1e-12, None)
        grad = design.T @ (p - y) + reg @ theta
        if float(np.max(np.abs(grad))) < tol:
            converged = True
            break
        hess = (design.T * weights) @ design + reg + np.eye(2, dtype=np.float64) * 1e-12
        try:
            delta = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break

        cur_loss = _nll(theta)
        step_scale = 1.0
        while step_scale >= 1e-6:
            cand = theta - step_scale * delta
            if _nll(cand) <= cur_loss + 1e-12:
                theta = cand
                break
            step_scale *= 0.5
        else:
            break
        if float(np.max(np.abs(step_scale * delta))) < tol:
            converged = True
            break

    return float(theta[0]), float(theta[1]), converged


def fit_temperature_scaling(
    y_true: NDArray[np.int64],
    logits: NDArray[np.float64],
    *,
    max_iter: int = 80,
    tol: float = 1e-9,
) -> float:
    """Fit positive temperature ``T > 0`` minimizing NLL of ``sigmoid(logits / T)``.

    Parameters
    ----------
    y_true : numpy.ndarray
        1D binary target labels in ``{0, 1}``.
    logits : numpy.ndarray
        1D finite model log-odds aligned with ``y_true``.
    max_iter : int, optional
        Maximum damped 1D Newton iterations on ``u = log(1 / T)``. Defaults to ``80``.
    tol : float, optional
        Gradient/step convergence tolerance. Defaults to ``1e-9``.

    Returns
    -------
    float
        Strictly positive temperature ``T``, defaulting to ``1.0`` for single-class
        or constant-logit inputs.
    """
    y = np.asarray(y_true, dtype=np.float64)
    eta = np.asarray(logits, dtype=np.float64)
    if np.unique(y).size < 2 or float(np.std(eta)) <= 1e-12:
        return 1.0

    log_inv_t = 0.0

    def _nll_u(u_val: float) -> float:
        scale = math.exp(float(np.clip(u_val, -6.0, 6.0)))
        z = scale * eta
        return float(np.sum(np.logaddexp(0.0, z) - y * z))

    for _ in range(max_iter):
        inv_t = math.exp(float(np.clip(log_inv_t, -6.0, 6.0)))
        z = inv_t * eta
        p = sigmoid(z)
        g_s = float(np.sum((p - y) * eta))
        h_s = float(np.sum(p * (1.0 - p) * eta * eta))
        g_u = inv_t * g_s
        h_u = inv_t * g_s + (inv_t * inv_t) * h_s
        if abs(g_u) < tol:
            break
        step = math.copysign(0.25, g_u) if h_u <= 1e-9 else float(np.clip(g_u / h_u, -2.0, 2.0))
        cur_loss = _nll_u(log_inv_t)
        alpha = 1.0
        while alpha >= 1e-5:
            cand = float(np.clip(log_inv_t - alpha * step, -6.0, 6.0))
            if _nll_u(cand) <= cur_loss + 1e-12:
                log_inv_t = cand
                break
            alpha *= 0.5
        if abs(alpha * step) < tol:
            break

    inv_t_opt = math.exp(float(np.clip(log_inv_t, -6.0, 6.0)))
    return float(1.0 / inv_t_opt)


def compute_binned_calibration(
    probs: NDArray[np.float64],
    labels: NDArray[np.float64],
    *,
    n_bins: int = 10,
) -> tuple[float, float, tuple[int, ...], tuple[float | None, ...], tuple[float | None, ...]]:
    """Compute equal-width binned ECE, MCE, and per-bin counts/confidences/accuracies.

    Uses closed left bound on the first bin (``[0, edge_1]``) and half-open bounds
    ``(edge_k, edge_{k+1}]`` on subsequent bins.

    Parameters
    ----------
    probs : numpy.ndarray
        1D array of finite probabilities in ``[0.0, 1.0]``.
    labels : numpy.ndarray
        1D array of binary ``{0.0, 1.0}`` labels aligned with ``probs``.
    n_bins : int, optional
        Positive number of equal-width probability bins. Defaults to ``10``.

    Returns
    -------
    tuple
        ``(ece, mce, bin_counts, bin_confidences, bin_accuracies)``.
    """
    n_samples = int(probs.size)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_counts: list[int] = []
    bin_confs: list[float | None] = []
    bin_accs: list[float | None] = []
    ece = 0.0
    mce = 0.0

    for idx in range(n_bins):
        lo = float(edges[idx])
        hi = float(edges[idx + 1])
        in_bin = (probs >= lo) & (probs <= hi) if idx == 0 else (probs > lo) & (probs <= hi)
        cnt = int(np.count_nonzero(in_bin))
        bin_counts.append(cnt)
        if cnt == 0:
            bin_confs.append(None)
            bin_accs.append(None)
            continue
        conf = float(np.mean(probs[in_bin]))
        acc = float(np.mean(labels[in_bin]))
        gap = abs(acc - conf)
        ece += (cnt / float(n_samples)) * gap
        mce = max(mce, gap)
        bin_confs.append(conf)
        bin_accs.append(acc)

    return ece, mce, tuple(bin_counts), tuple(bin_confs), tuple(bin_accs)


def _average_ranks(arr: NDArray[np.float64]) -> NDArray[np.float64]:
    n = int(arr.size)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    if n == 1:
        ranks = np.empty(1, dtype=np.float64)
        ranks[order[0]] = 1.0
        return ranks
    sorted_vals = arr[order]
    if np.all(np.isfinite(sorted_vals)):
        boundaries = np.flatnonzero(np.diff(sorted_vals) != 0.0) + 1
    else:
        # Preserve exact `==` tie semantics for ±inf and NaN values.
        boundaries = np.flatnonzero(sorted_vals[1:] != sorted_vals[:-1]) + 1
    starts = np.empty(boundaries.size + 1, dtype=np.intp)
    starts[0] = 0
    starts[1:] = boundaries
    ends = np.empty(boundaries.size + 1, dtype=np.intp)
    ends[:-1] = boundaries
    ends[-1] = n
    counts = ends - starts
    avg_ranks = 0.5 * ((starts + 1) + ends)
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.repeat(avg_ranks, counts)
    return ranks


def spearman_rank_correlation(
    a: NDArray[Any] | Sequence[float],
    b: NDArray[Any] | Sequence[float],
    *,
    constant_value: float = float("nan"),
) -> float:
    """Compute dependency-free tie-aware Spearman rank correlation.

    Parameters
    ----------
    a, b : array_like
        Finite numeric arrays sharing identical shape. Flattened prior to ranking.
    constant_value : float, optional
        Value returned when either array has zero rank variance. Defaults to ``NaN``.

    Returns
    -------
    float
        Spearman rank correlation in ``[-1.0, 1.0]``, ``NaN`` if fewer than 3
        elements are provided, or ``constant_value`` for degenerate constant inputs.
    """
    try:
        x = np.asarray(a, dtype=np.float64).ravel()
        y = np.asarray(b, dtype=np.float64).ravel()
    except (TypeError, ValueError) as exc:
        raise InputError(f"Arrays must be numeric for Spearman correlation: {exc}") from exc

    if x.shape != y.shape:
        raise InputError(
            f"Arrays must share identical shape for Spearman correlation; "
            f"got {x.shape} and {y.shape}."
        )
    if x.size < 3:
        return float("nan")
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise InputError("Arrays must contain only finite values for Spearman correlation.")

    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if denom <= 1e-15:
        return float(constant_value)
    return float(np.sum(rx * ry) / denom)


def icc_absolute_agreement(
    a: NDArray[Any] | Sequence[float],
    b: NDArray[Any] | Sequence[float],
) -> float:
    """Compute two-way random-effects absolute-agreement single-measure ICC(A,1).

    Evaluated for ``k = 2`` paired measurements (e.g., baseline vs. perturbed).

    Parameters
    ----------
    a, b : array_like
        1D equal-length finite numeric arrays.

    Returns
    -------
    float
        ICC(A,1) coefficient (``1.0`` for identical constant vectors, ``NaN`` when
        ``n < 3`` or when the denominator is degenerate).
    """
    try:
        x = np.asarray(a, dtype=np.float64)
        y = np.asarray(b, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"Arrays must be numeric for ICC(A,1): {exc}") from exc

    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise InputError(
            f"Arrays must be 1D with equal length for ICC(A,1); got {x.shape} and {y.shape}."
        )
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise InputError("Arrays must contain only finite values for ICC(A,1).")

    n = int(x.size)
    if n < 3:
        return float("nan")

    mat = np.column_stack([x, y])
    k = 2
    grand_mean = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)
    ss_rows = k * float(np.sum((row_means - grand_mean) ** 2))
    ss_cols = n * float(np.sum((col_means - grand_mean) ** 2))
    ss_tot = float(np.sum((mat - grand_mean) ** 2))
    ss_err = max(0.0, ss_tot - ss_rows - ss_cols)
    ms_r = ss_rows / (n - 1)
    ms_c = ss_cols / (k - 1)
    ms_e = ss_err / ((n - 1) * (k - 1))
    denom = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    if denom <= 1e-15:
        return 1.0 if ss_tot <= 1e-15 else float("nan")
    return float((ms_r - ms_e) / denom)


def _json_float_or_none(value: float) -> float | None:
    """Convert non-finite floats to ``None`` for strict RFC-8259 JSON serialization."""
    return float(value) if math.isfinite(value) else None


def _check_no_bool_or_str_input(values: Any, name: str) -> None:
    """Reject booleans, strings, bytes, and complex values before float64 coercion."""
    if isinstance(values, np.ndarray):
        arr = cast(NDArray[Any], values)
        if np.issubdtype(arr.dtype, np.bool_):
            raise InputError(f"{name} must contain numeric values, not booleans.")
        if arr.dtype.kind in {"U", "S"}:
            raise InputError(f"{name} must contain numeric values, not strings or bytes.")
        if np.issubdtype(arr.dtype, np.complexfloating) or np.iscomplexobj(arr):
            raise InputError(f"{name} must contain real numeric values, not complex numbers.")
        if arr.dtype == object:
            for item in arr.flat:
                if isinstance(item, bool | np.bool_):
                    raise InputError(f"{name} must contain numeric values, not booleans.")
                if isinstance(item, str | bytes | bytearray | np.str_ | np.bytes_):
                    raise InputError(f"{name} must contain numeric values, not strings or bytes.")
                if isinstance(item, complex | np.complexfloating):
                    raise InputError(
                        f"{name} must contain real numeric values, not complex numbers."
                    )
        return
    if isinstance(values, str | bytes | bytearray):
        raise InputError(f"{name} must contain numeric values, not strings or bytes.")
    if isinstance(values, bool | np.bool_):
        raise InputError(f"{name} must contain numeric values, not booleans.")
    if isinstance(values, complex | np.complexfloating):
        raise InputError(f"{name} must contain real numeric values, not complex numbers.")
    if isinstance(values, Sequence):
        for item in cast(Sequence[Any], values):
            _check_no_bool_or_str_input(item, name)


def _validate_numeric_1d(
    values: Any,
    name: str,
    *,
    allow_nan: bool = False,
    allow_empty: bool = False,
) -> NDArray[np.float64]:
    """Validate a 1D numeric array, rejecting booleans, non-numeric entries, and inf."""
    _check_no_bool_or_str_input(values, name)
    raw = np.asarray(values)
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InputError(f"{name} must be numeric: {exc}") from exc
    if arr.ndim != 1:
        raise InputError(f"{name} must be a 1D array, got shape {arr.shape}.")
    if not allow_empty and arr.size == 0:
        raise InputError(f"{name} must not be empty.")
    if np.any(np.isinf(arr)):
        raise InputError(f"{name} must not contain infinite values (+/-inf).")
    if not allow_nan and not np.all(np.isfinite(arr)):
        raise InputError(f"{name} must contain only finite numeric values.")
    return arr


def _validate_binary_labels_1d(
    y_true: Any,
    *,
    name: str = "y_true",
    require_both_classes: bool = True,
) -> NDArray[np.int64]:
    """Validate a 1D binary label array with values strictly in ``{0, 1}``."""
    raw = np.asarray(y_true)
    if raw.ndim != 1 or raw.size == 0:
        raise InputError(f"{name} must be a non-empty 1D array, got shape {raw.shape}.")
    if raw.dtype.kind in {"U", "S"}:
        raise InputError(f"{name} must contain binary numeric or bool labels, not strings.")
    if np.issubdtype(raw.dtype, np.complexfloating) or np.iscomplexobj(raw):
        raise InputError(f"{name} must contain binary numeric or bool labels, not complex numbers.")
    if raw.dtype == object:
        for item in raw.flat:
            if isinstance(item, str | bytes | bytearray | np.str_ | np.bytes_):
                raise InputError(f"{name} must contain binary numeric or bool labels, not strings.")
            if isinstance(item, complex | np.complexfloating):
                raise InputError(
                    f"{name} must contain binary numeric or bool labels, not complex numbers."
                )
    if np.issubdtype(raw.dtype, np.bool_):
        y = raw.astype(np.int64)
    else:
        try:
            y_float = np.asarray(raw, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise InputError(f"{name} must contain binary labels in {{0, 1}}: {exc}") from exc
        if not np.all(np.isfinite(y_float)) or not np.all((y_float == 0.0) | (y_float == 1.0)):
            raise InputError(f"{name} must contain only binary values in {{0, 1}}.")
        y = y_float.astype(np.int64)
    if require_both_classes and np.unique(y).size < 2:
        raise InputError(f"{name} must contain both classes (0 and 1).")
    return y


def _validate_nonempty_str_1d(values: Any, expected_len: int, name: str) -> NDArray[np.str_]:
    """Validate a 1D array of non-empty strings matching ``expected_len``."""
    raw = np.asarray(values, dtype=object)
    if raw.ndim != 1 or raw.size != expected_len:
        raise InputError(
            f"{name} must be a 1D array with length {expected_len}, got shape {raw.shape}."
        )
    cleaned: list[str] = []
    for entry in raw.tolist():
        if type(entry) is not str or not entry.strip():
            raise InputError(f"All entries in {name} must be non-empty strings.")
        cleaned.append(entry.strip())
    return np.asarray(cleaned, dtype=np.str_)


def _validate_int_scalar(name: str, value: Any, *, minimum: int | None = None) -> int:
    """Validate an integer scalar, rejecting booleans and optional lower bound violations."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise InputError(f"{name} must be an integer, got {value!r}.")
    ival = int(value.item() if isinstance(value, np.generic) else value)
    if minimum is not None and ival < minimum:
        raise InputError(f"{name} must be an integer >= {minimum}, got {ival}.")
    return ival


def _tie_sum_and_ranks(values: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    """Return 1-based average ranks aligned with ``values`` and ``sum(t^3 - t)``."""
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    n = int(sorted_vals.size)
    ranks = np.empty(n, dtype=np.float64)
    tie_sum = 0.0
    idx = 0
    while idx < n:
        end = idx + 1
        while end < n and sorted_vals[end] == sorted_vals[idx]:
            end += 1
        t = end - idx
        if t > 1:
            tie_sum += float(t * t * t - t)
        ranks[order[idx:end]] = 0.5 * ((idx + 1) + end)
        idx = end
    return ranks, tie_sum


def benjamini_hochberg_fdr(
    p_values: NDArray[Any] | Sequence[float],
) -> NDArray[np.float64]:
    """Compute exact Benjamini-Hochberg step-up FDR q-values.

    ``NaN`` entries are excluded from the hypothesis test count ``m`` and
    preserved as ``NaN`` at their original indices. Infinities, booleans,
    non-1D inputs, and finite values outside ``[0.0, 1.0]`` raise
    :class:`~pynumbra.errors.InputError`.

    Parameters
    ----------
    p_values : array_like
        1D numeric array of p-values in ``[0.0, 1.0]`` (unitless; ``NaN`` allowed).

    Returns
    -------
    numpy.ndarray
        1D ``float64`` array of adjusted q-values aligned with ``p_values``,
        satisfying ``p <= q <= 1.0``, monotonicity with respect to ``p``, and
        identical q-values across tied p-values. Returns all-``NaN`` for empty or
        all-``NaN`` inputs.
    """
    arr = _validate_numeric_1d(p_values, "p_values", allow_nan=True, allow_empty=True)
    finite_mask = np.isfinite(arr)
    finite_vals = arr[finite_mask]
    if np.any((finite_vals < 0.0) | (finite_vals > 1.0)):
        raise InputError("Finite entries in p_values must lie strictly in [0.0, 1.0].")

    out = np.full(arr.shape, np.nan, dtype=np.float64)
    valid_idx = np.flatnonzero(finite_mask)
    m = int(valid_idx.size)
    if m == 0:
        return out

    p_valid = arr[valid_idx]
    order = np.argsort(p_valid, kind="mergesort")
    sorted_p = p_valid[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    raw_q = (float(m) * sorted_p) / ranks
    monotone_q = np.minimum(1.0, np.minimum.accumulate(raw_q[::-1])[::-1])
    out[valid_idx[order]] = monotone_q
    return out


def mann_whitney_u_two_sided_pvalue(
    y_true: NDArray[Any] | Sequence[int] | Sequence[bool],
    scores: NDArray[Any] | Sequence[float],
    *,
    use_continuity: bool = True,
) -> float:
    """Compute tie-corrected two-sided asymptotic Mann-Whitney U p-value.

    Evaluates ``U = R_1 - n_1 (n_1 + 1) / 2`` with exact tie-corrected variance
    ``var = (n_1 n_0 / 12) * ((N + 1) - sum(t^3 - t) / (N (N - 1)))``, optional
    ``0.5`` continuity correction, and normal tail ``math.erfc(|z| / sqrt(2))``.

    Parameters
    ----------
    y_true : array_like
        1D binary labels in ``{0, 1}`` with both classes present.
    scores : array_like
        1D finite numeric scores aligned with ``y_true`` (unitless; booleans rejected).
    use_continuity : bool, optional
        Whether to apply the ``0.5`` continuity correction to ``|U - mu|``.
        Defaults to ``True``.

    Returns
    -------
    float
        Two-sided asymptotic p-value in ``[0.0, 1.0]`` (returns ``1.0`` cleanly
        when all pooled scores are tied).
    """
    if type(use_continuity) is not bool:
        raise InputError(f"use_continuity must be a boolean, got {use_continuity!r}.")
    y = _validate_binary_labels_1d(y_true, name="y_true", require_both_classes=True)
    s = _validate_numeric_1d(scores, "scores", allow_nan=False, allow_empty=False)
    if s.shape != y.shape:
        raise InputError(f"scores length ({s.size}) must match y_true length ({y.size}).")

    n1 = int(np.count_nonzero(y == 1))
    n0 = int(np.count_nonzero(y == 0))
    n = n1 + n0
    if float(np.ptp(s)) == 0.0:
        return 1.0

    ranks, tie_sum = _tie_sum_and_ranks(s)
    r1 = float(np.sum(ranks[y == 1]))
    u_stat = r1 - (n1 * (n1 + 1)) / 2.0
    mu = (n1 * n0) / 2.0
    tie_term = tie_sum / float(n * (n - 1))
    var = (n1 * n0 / 12.0) * ((n + 1.0) - tie_term)
    if var <= 0.0:
        return 1.0

    diff = abs(u_stat - mu)
    if use_continuity:
        diff = max(0.0, diff - 0.5)
    z_score = diff / math.sqrt(var)
    return float(math.erfc(z_score / math.sqrt(2.0)))


def stratified_mann_whitney_pvalue(
    y_true: NDArray[Any] | Sequence[int] | Sequence[bool],
    scores: NDArray[Any] | Sequence[float],
    site_ids: NDArray[Any] | Sequence[str],
    *,
    min_site_samples: int = 2,
) -> float:
    """Compute van Elteren (1960) site-stratified two-sided Mann-Whitney U p-value.

    Each qualifying site stratum (finite ``N_s >= min_site_samples`` with both
    classes present) is weighted by ``1 / (N_s + 1)`` so consistent multi-site
    effects combine while opposite-sign site effects cancel without pooled
    Simpson's paradox.

    Parameters
    ----------
    y_true : array_like
        1D binary labels in ``{0, 1}``.
    scores : array_like
        1D numeric scores aligned with ``y_true`` (``NaN`` entries are excluded
        per site; ``±inf`` and booleans are rejected).
    site_ids : array_like
        1D non-empty site identifiers aligned with ``y_true``.
    min_site_samples : int, optional
        Minimum number of finite samples required for a site to contribute
        (``>= 2``). Defaults to ``2``.

    Returns
    -------
    float
        Two-sided stratified p-value in ``[0.0, 1.0]``, ``NaN`` if no site
        qualifies, or ``1.0`` if total stratified variance is zero.
    """
    min_n = _validate_int_scalar("min_site_samples", min_site_samples, minimum=2)
    y = _validate_binary_labels_1d(y_true, name="y_true", require_both_classes=False)
    s = _validate_numeric_1d(scores, "scores", allow_nan=True, allow_empty=False)
    if s.shape != y.shape:
        raise InputError(f"scores length ({s.size}) must match y_true length ({y.size}).")
    sites = _validate_nonempty_str_1d(site_ids, int(y.size), "site_ids")

    total_diff = 0.0
    total_var = 0.0
    qualifying = 0
    for site in sorted(set(sites.tolist())):
        mask = (sites == site) & np.isfinite(s)
        n_s = int(np.count_nonzero(mask))
        if n_s < min_n:
            continue
        ys = y[mask]
        n1 = int(np.count_nonzero(ys == 1))
        n0 = int(np.count_nonzero(ys == 0))
        if n1 == 0 or n0 == 0:
            continue

        qualifying += 1
        ss = s[mask]
        w_s = 1.0 / float(n_s + 1)
        if float(np.ptp(ss)) == 0.0:
            continue
        ranks, tie_sum = _tie_sum_and_ranks(ss)
        r1 = float(np.sum(ranks[ys == 1]))
        u_s = r1 - (n1 * (n1 + 1)) / 2.0
        mu_s = (n1 * n0) / 2.0
        tie_term = tie_sum / float(n_s * (n_s - 1))
        var_s = (n1 * n0 / 12.0) * ((n_s + 1.0) - tie_term)
        if var_s <= 0.0:
            continue
        total_diff += w_s * (u_s - mu_s)
        total_var += (w_s * w_s) * var_s

    if qualifying == 0:
        return float("nan")
    if total_var <= 0.0:
        return 1.0
    z_score = abs(total_diff) / math.sqrt(total_var)
    return float(math.erfc(z_score / math.sqrt(2.0)))


def kruskal_wallis_eta_squared(
    values: NDArray[Any] | Sequence[float],
    groups: NDArray[Any] | Sequence[Any],
) -> tuple[float, float]:
    """Compute tie-corrected Kruskal-Wallis ``H`` statistic and rank effect size ``eta2_H``.

    Uses Tomczak & Tomczak (2014):
    ``eta2_H = min(1.0, max(0.0, (H - k + 1) / (n - k)))`` for ``n > k``,
    and ``NaN`` when ``n <= k``. Non-finite (``NaN``) entries are excluded before
    ranking; ``±inf`` and booleans are rejected.

    Parameters
    ----------
    values : array_like
        1D numeric observations (``NaN`` allowed and excluded; ``±inf`` and
        booleans rejected).
    groups : array_like
        1D group labels aligned with ``values``. Must contain at least two
        non-empty groups among finite entries.

    Returns
    -------
    tuple[float, float]
        Pair ``(h_stat, eta2_h)`` where ``h_stat >= 0.0`` and ``eta2_h`` is in
        ``[0.0, 1.0]`` (or ``NaN`` when ``n <= k``). Returns ``(0.0, 0.0)`` when
        all finite observations are tied.
    """
    vals = _validate_numeric_1d(values, "values", allow_nan=True, allow_empty=False)
    grp_raw = np.asarray(groups, dtype=object)
    if grp_raw.ndim != 1 or grp_raw.size != vals.size:
        raise InputError(
            f"groups must be 1D with length matching values ({vals.size}), "
            f"got shape {grp_raw.shape}."
        )

    fin = np.isfinite(vals)
    v_fin = vals[fin]
    g_fin = grp_raw[fin]
    unique_groups: list[Any] = []
    seen_groups: set[Any] = set()
    for entry in g_fin.tolist():
        if entry is None:
            raise InputError("groups must not contain None values for finite observations.")
        if isinstance(entry, str) and not entry.strip():
            raise InputError("groups must not contain empty string labels.")
        if isinstance(entry, float | np.floating) and not math.isfinite(float(cast(Any, entry))):
            raise InputError("groups must not contain non-finite numeric values.")
        if entry not in seen_groups:
            seen_groups.add(entry)
            unique_groups.append(entry)

    k = len(unique_groups)
    if k < 2:
        raise InputError(
            "kruskal_wallis_eta_squared requires at least 2 non-empty groups with finite values."
        )

    n = int(v_fin.size)
    if float(np.ptp(v_fin)) == 0.0:
        return 0.0, 0.0

    ranks, tie_sum = _tie_sum_and_ranks(v_fin)
    sum_r2_over_n = 0.0
    for grp in unique_groups:
        mask = np.array([item == grp for item in g_fin.tolist()], dtype=np.bool_)
        n_g = int(np.count_nonzero(mask))
        r_sum = float(np.sum(ranks[mask]))
        sum_r2_over_n += (r_sum * r_sum) / float(n_g)

    h_raw = (12.0 / float(n * (n + 1))) * sum_r2_over_n - 3.0 * float(n + 1)
    tie_denom = 1.0 - tie_sum / float(n * n * n - n)
    if tie_denom <= 0.0:
        return 0.0, 0.0
    h_stat = max(0.0, float(h_raw / tie_denom))
    if n <= k:
        return h_stat, float("nan")
    eta2_h = float(min(1.0, max(0.0, (h_stat - k + 1.0) / float(n - k))))
    return h_stat, eta2_h


def label_stratified_site_rank_eta_squared(
    values: NDArray[Any] | Sequence[float],
    y_true: NDArray[Any] | Sequence[int] | Sequence[bool],
    site_ids: NDArray[Any] | Sequence[str],
    *,
    min_stratum_samples: int = 2,
) -> float:
    """Compute sample-weighted label-conditioned Kruskal-Wallis ``eta2_H`` across sites.

    Evaluates :func:`kruskal_wallis_eta_squared` across ``site_ids`` separately
    within ``y_true == 0`` and ``y_true == 1``, retaining only sites with at least
    ``min_stratum_samples`` finite observations inside each class stratum and
    requiring at least two qualifying sites per stratum.

    Parameters
    ----------
    values : array_like
        1D numeric feature values (``NaN`` excluded; ``±inf`` and booleans rejected).
    y_true : array_like
        1D binary labels in ``{0, 1}`` aligned with ``values``.
    site_ids : array_like
        1D non-empty site identifiers aligned with ``values``.
    min_stratum_samples : int, optional
        Minimum finite observations required per site within a class stratum
        (``>= 2``). Defaults to ``2``.

    Returns
    -------
    float
        Sample-size-weighted mean ``eta2_H`` in ``[0.0, 1.0]``, or ``NaN`` if
        neither class stratum qualifies.
    """
    min_n = _validate_int_scalar("min_stratum_samples", min_stratum_samples, minimum=2)
    vals = _validate_numeric_1d(values, "values", allow_nan=True, allow_empty=False)
    y = _validate_binary_labels_1d(y_true, name="y_true", require_both_classes=False)
    if y.shape != vals.shape:
        raise InputError(f"y_true length ({y.size}) must match values length ({vals.size}).")
    sites = _validate_nonempty_str_1d(site_ids, int(vals.size), "site_ids")

    eta2_list: list[float] = []
    weights: list[int] = []
    unique_sites = sorted(set(sites.tolist()))
    for cls in (0, 1):
        cls_mask = (y == cls) & np.isfinite(vals)
        keep_sites = [
            site
            for site in unique_sites
            if int(np.count_nonzero(cls_mask & (sites == site))) >= min_n
        ]
        if len(keep_sites) < 2:
            continue
        sub_mask = cls_mask & np.isin(sites, keep_sites)
        _, eta2_h = kruskal_wallis_eta_squared(vals[sub_mask], sites[sub_mask])
        if math.isfinite(eta2_h):
            eta2_list.append(eta2_h)
            weights.append(int(np.count_nonzero(sub_mask)))

    if not eta2_list:
        return float("nan")
    return float(np.average(eta2_list, weights=weights))


@dataclass(frozen=True, slots=True)
class PairedAurocDiffResult:
    """Paired (optionally patient-clustered) bootstrap AUROC difference summary.

    Contains no raw ``patient_id`` strings. Non-finite floating-point fields
    serialize as ``None`` under strict RFC-8259 JSON.

    Parameters
    ----------
    auroc_a : float
        Observed tie-aware AUROC of model/scorer A in ``[0.0, 1.0]``.
    auroc_b : float
        Observed tie-aware AUROC of model/scorer B in ``[0.0, 1.0]``.
    delta_auroc : float
        Observed difference ``auroc_a - auroc_b``.
    ci_low : float
        Lower percentile bootstrap confidence bound (``NaN`` if zero valid draws).
    ci_high : float
        Upper percentile bootstrap confidence bound (``NaN`` if zero valid draws).
    two_sided_p_value : float
        Phipson-Smyth smoothed two-sided bootstrap p-value in ``(0.0, 1.0]``
        (``NaN`` if zero valid draws).
    n_bootstrap : int
        Total number of bootstrap replicates attempted.
    n_valid_draws : int
        Number of non-degenerate replicates containing both binary classes.
    n_samples : int
        Total number of evaluated observations.
    n_clusters : int
        Number of resampled clusters (unique patients if clustered, else ``n_samples``).
    clustered : bool
        Whether patient-level cluster resampling was performed.
    ci_level : float
        Nominal confidence level strictly in ``(0.0, 1.0)``.
    seed : int
        Deterministic NumPy random seed used for resampling.
    """

    auroc_a: float
    auroc_b: float
    delta_auroc: float
    ci_low: float
    ci_high: float
    two_sided_p_value: float
    n_bootstrap: int
    n_valid_draws: int
    n_samples: int
    n_clusters: int
    clustered: bool
    ci_level: float
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize the paired bootstrap result strictly to JSON without patient IDs."""
        return {
            "auroc_a": _json_float_or_none(self.auroc_a),
            "auroc_b": _json_float_or_none(self.auroc_b),
            "delta_auroc": _json_float_or_none(self.delta_auroc),
            "ci_low": _json_float_or_none(self.ci_low),
            "ci_high": _json_float_or_none(self.ci_high),
            "two_sided_p_value": _json_float_or_none(self.two_sided_p_value),
            "n_bootstrap": self.n_bootstrap,
            "n_valid_draws": self.n_valid_draws,
            "n_samples": self.n_samples,
            "n_clusters": self.n_clusters,
            "clustered": self.clustered,
            "ci_level": self.ci_level,
            "seed": self.seed,
        }


def _validate_bootstrap_options(
    n_bootstrap: int,
    ci_level: float,
    seed: int,
) -> tuple[int, float, int]:
    """Validate bootstrap replicate count, confidence level, and deterministic seed."""
    n_boot = _validate_int_scalar("n_bootstrap", n_bootstrap, minimum=10)
    seed_int = _validate_int_scalar("seed", seed, minimum=0)
    raw_ci: Any = ci_level
    if isinstance(raw_ci, bool | np.bool_) or not isinstance(
        raw_ci, int | float | np.integer | np.floating
    ):
        raise InputError(f"ci_level must be a finite scalar in (0.0, 1.0), got {ci_level!r}.")
    ci_val = float(raw_ci.item() if isinstance(raw_ci, np.generic) else raw_ci)
    if not math.isfinite(ci_val) or not (0.0 < ci_val < 1.0):
        raise InputError(f"ci_level must be strictly in (0.0, 1.0), got {ci_level!r}.")
    return n_boot, ci_val, seed_int


def _prepare_bootstrap_clusters(
    n_samples: int,
    patient_ids: NDArray[Any] | Sequence[str] | None,
) -> tuple[list[NDArray[np.int64]], int, bool]:
    """Canonicalize optional patient IDs into sorted cluster row-index arrays."""
    if patient_ids is None:
        return [], n_samples, False
    pids = _validate_nonempty_str_1d(patient_ids, n_samples, "patient_ids")
    unique_pids = sorted(set(pids.tolist()))
    cluster_indices = [
        np.flatnonzero(pids == pid).astype(np.int64, copy=False) for pid in unique_pids
    ]
    return cluster_indices, len(cluster_indices), True


def validate_nonempty_str_1d(values: Any, expected_len: int, name: str) -> NDArray[np.str_]:
    """Validate a 1D array of non-empty strings matching ``expected_len``.

    Parameters
    ----------
    values : array_like
        1D sequence or array of non-empty string values.
    expected_len : int
        Required length along axis 0.
    name : str
        Argument name used in error messages.

    Returns
    -------
    numpy.ndarray
        1D stripped Unicode string array of length ``expected_len``.
    """
    return _validate_nonempty_str_1d(values, expected_len, name)


def prepare_bootstrap_clusters(
    n_samples: int,
    patient_ids: NDArray[Any] | Sequence[str] | None,
) -> tuple[list[NDArray[np.int64]], int, bool]:
    """Canonicalize optional patient IDs into sorted cluster row-index arrays.

    Delegates directly to :func:`_prepare_bootstrap_clusters`.

    Parameters
    ----------
    n_samples : int
        Total number of aligned observations.
    patient_ids : Sequence[str] | numpy.ndarray | None
        Optional 1D non-empty patient identifiers aligned with observations.

    Returns
    -------
    tuple[list[numpy.ndarray], int, bool]
        ``(cluster_indices, n_clusters, clustered)``.
    """
    return _prepare_bootstrap_clusters(n_samples, patient_ids)


def draw_bootstrap_indices(
    rng: np.random.Generator,
    cluster_indices: list[NDArray[np.int64]],
    n_clusters: int,
    clustered: bool,
) -> NDArray[np.int64]:
    """Draw one bootstrap replicate of row indices (cluster-level when enabled).

    Delegates directly to :func:`_draw_bootstrap_indices`.

    Parameters
    ----------
    rng : numpy.random.Generator
        Deterministic random number generator.
    cluster_indices : list[numpy.ndarray]
        Row-index arrays per unique patient cluster.
    n_clusters : int
        Number of clusters (or samples when ``clustered=False``).
    clustered : bool
        Whether to resample at the patient cluster level.

    Returns
    -------
    numpy.ndarray
        1D ``int64`` index array for one bootstrap replicate.
    """
    return _draw_bootstrap_indices(rng, cluster_indices, n_clusters, clustered)


def _draw_bootstrap_indices(
    rng: np.random.Generator,
    cluster_indices: list[NDArray[np.int64]],
    n_clusters: int,
    clustered: bool,
) -> NDArray[np.int64]:
    """Draw one bootstrap replicate of row indices (cluster-level when enabled)."""
    picked = rng.integers(0, n_clusters, size=n_clusters)
    if clustered:
        return np.concatenate([cluster_indices[int(c)] for c in picked])
    return np.asarray(picked, dtype=np.int64)


def _summarize_bootstrap_deltas(
    deltas: list[float],
    ci_level: float,
) -> tuple[int, float, float, float]:
    """Compute percentile CI and Phipson-Smyth two-sided p-value from delta draws."""
    n_valid = len(deltas)
    if n_valid == 0:
        return 0, float("nan"), float("nan"), float("nan")
    arr = np.asarray(deltas, dtype=np.float64)
    tail = 0.5 * (1.0 - ci_level)
    ci_low = float(np.quantile(arr, tail))
    ci_high = float(np.quantile(arr, 1.0 - tail))
    n_le = int(np.count_nonzero(arr <= 0.0))
    n_ge = int(np.count_nonzero(arr >= 0.0))
    denom = float(n_valid + 1)
    p_val = float(min(1.0, 2.0 * min((n_le + 1.0) / denom, (n_ge + 1.0) / denom)))
    return n_valid, ci_low, ci_high, p_val


@dataclass(frozen=True, slots=True)
class PairedBrierDiffResult:
    """Paired (optionally patient-clustered) bootstrap Brier-score difference summary.

    Contains no raw ``patient_id`` strings. Non-finite floating-point fields
    serialize as ``None`` under strict RFC-8259 JSON. Note sign convention:
    ``delta_brier = brier_a - brier_b`` (negative values favor model A).

    Parameters
    ----------
    brier_a : float
        Observed Brier score of model A in ``[0.0, 1.0]``.
    brier_b : float
        Observed Brier score of model B in ``[0.0, 1.0]``.
    delta_brier : float
        Observed difference ``brier_a - brier_b`` (negative indicates lower error
        for model A).
    ci_low : float
        Lower percentile bootstrap confidence bound.
    ci_high : float
        Upper percentile bootstrap confidence bound.
    two_sided_p_value : float
        Phipson-Smyth smoothed two-sided bootstrap p-value in ``(0.0, 1.0]``.
    n_bootstrap : int
        Total number of bootstrap replicates attempted.
    n_valid_draws : int
        Number of valid replicates contributing to the interval and p-value.
    n_samples : int
        Total number of evaluated observations.
    n_clusters : int
        Number of resampled clusters (unique patients if clustered, else ``n_samples``).
    clustered : bool
        Whether patient-level cluster resampling was performed.
    ci_level : float
        Nominal confidence level strictly in ``(0.0, 1.0)``.
    seed : int
        Deterministic NumPy random seed used for resampling.
    """

    brier_a: float
    brier_b: float
    delta_brier: float
    ci_low: float
    ci_high: float
    two_sided_p_value: float
    n_bootstrap: int
    n_valid_draws: int
    n_samples: int
    n_clusters: int
    clustered: bool
    ci_level: float
    seed: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize the paired Brier bootstrap result strictly to JSON without patient IDs."""
        return {
            "brier_a": _json_float_or_none(self.brier_a),
            "brier_b": _json_float_or_none(self.brier_b),
            "delta_brier": _json_float_or_none(self.delta_brier),
            "ci_low": _json_float_or_none(self.ci_low),
            "ci_high": _json_float_or_none(self.ci_high),
            "two_sided_p_value": _json_float_or_none(self.two_sided_p_value),
            "n_bootstrap": self.n_bootstrap,
            "n_valid_draws": self.n_valid_draws,
            "n_samples": self.n_samples,
            "n_clusters": self.n_clusters,
            "clustered": self.clustered,
            "ci_level": self.ci_level,
            "seed": self.seed,
        }


def paired_bootstrap_auroc_diff(
    y_true: NDArray[Any] | Sequence[int] | Sequence[bool],
    scores_a: NDArray[Any] | Sequence[float],
    scores_b: NDArray[Any] | Sequence[float],
    *,
    patient_ids: NDArray[Any] | Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> PairedAurocDiffResult:
    """Compare two binary scorers via paired (optionally patient-clustered) bootstrap.

    Canonicalized cluster indices are drawn once per replicate so both scorers
    are evaluated on identical resampled rows. Degenerate single-class draws are
    skipped and tracked in ``n_valid_draws``. The two-sided p-value uses
    Phipson-Smyth smoothing:
    ``min(1.0, 2.0 * min((n_le + 1) / (n_valid + 1), (n_ge + 1) / (n_valid + 1)))``
    where ``n_le = count(d <= 0)`` and ``n_ge = count(d >= 0)``.

    Parameters
    ----------
    y_true : array_like
        1D binary labels in ``{0, 1}`` with both classes present.
    scores_a : array_like
        1D finite numeric scores for scorer A aligned with ``y_true``.
    scores_b : array_like
        1D finite numeric scores for scorer B aligned with ``y_true``.
    patient_ids : Sequence[str] | numpy.ndarray | None, optional
        Optional 1D non-empty patient identifiers aligned with ``y_true`` for
        cluster bootstrap resampling. When ``None``, individual rows are resampled.
    n_bootstrap : int, optional
        Number of bootstrap replicates (``>= 10``). Defaults to ``1000``.
    ci_level : float, optional
        Confidence interval level strictly in ``(0.0, 1.0)``. Defaults to ``0.95``.
    seed : int, optional
        Deterministic NumPy random seed. Defaults to ``0``.

    Returns
    -------
    PairedAurocDiffResult
        Observed AUROCs, difference ``auroc_a - auroc_b``, percentile CI,
        Phipson-Smyth two-sided p-value, and replicate counts (zero raw patient IDs).
    """
    y = _validate_binary_labels_1d(y_true, name="y_true", require_both_classes=True)
    sa = _validate_numeric_1d(scores_a, "scores_a", allow_nan=False, allow_empty=False)
    sb = _validate_numeric_1d(scores_b, "scores_b", allow_nan=False, allow_empty=False)
    if sa.shape != y.shape or sb.shape != y.shape:
        raise InputError(
            "scores_a and scores_b must match y_true length "
            f"({y.size}); got {sa.size} and {sb.size}."
        )
    n_boot, ci_val, seed_int = _validate_bootstrap_options(n_bootstrap, ci_level, seed)
    n_samples = int(y.size)
    cluster_indices, n_clusters, clustered = _prepare_bootstrap_clusters(n_samples, patient_ids)

    auroc_a = tie_aware_auroc(y, sa)
    auroc_b = tie_aware_auroc(y, sb)
    delta_obs = float(auroc_a - auroc_b)

    rng = np.random.default_rng(seed_int)
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = _draw_bootstrap_indices(rng, cluster_indices, n_clusters, clustered)
        yb = y[idx]
        n_pos = int(np.count_nonzero(yb == 1))
        if n_pos == 0 or n_pos == yb.size:
            continue
        diff = tie_aware_auroc(yb, sa[idx]) - tie_aware_auroc(yb, sb[idx])
        deltas.append(float(diff))

    n_valid, ci_low, ci_high, p_val = _summarize_bootstrap_deltas(deltas, ci_val)
    return PairedAurocDiffResult(
        auroc_a=auroc_a,
        auroc_b=auroc_b,
        delta_auroc=delta_obs,
        ci_low=ci_low,
        ci_high=ci_high,
        two_sided_p_value=p_val,
        n_bootstrap=n_boot,
        n_valid_draws=n_valid,
        n_samples=n_samples,
        n_clusters=n_clusters,
        clustered=clustered,
        ci_level=ci_val,
        seed=seed_int,
    )


def paired_bootstrap_brier_diff(
    y_true: NDArray[Any] | Sequence[int] | Sequence[bool],
    probs_a: NDArray[Any] | Sequence[float],
    probs_b: NDArray[Any] | Sequence[float],
    *,
    patient_ids: NDArray[Any] | Sequence[str] | None = None,
    n_bootstrap: int = 1000,
    ci_level: float = 0.95,
    seed: int = 0,
) -> PairedBrierDiffResult:
    """Compare two probability models via paired (patient-clustered) bootstrap Brier diff.

    Reuses canonicalized cluster-index resampling shared with
    :func:`paired_bootstrap_auroc_diff`. Computes
    ``delta_brier = brier_a - brier_b`` (negative values indicate model A has
    lower squared probability error than model B) and reports a Phipson-Smyth
    smoothed two-sided bootstrap p-value.

    Parameters
    ----------
    y_true : array_like
        1D binary labels in ``{0, 1}`` (or ``bool``). Single-class cohorts are valid.
    probs_a : array_like
        1D finite numeric probabilities in ``[0.0, 1.0]`` for model A aligned with ``y_true``.
    probs_b : array_like
        1D finite numeric probabilities in ``[0.0, 1.0]`` for model B aligned with ``y_true``.
    patient_ids : Sequence[str] | numpy.ndarray | None, optional
        Optional 1D non-empty patient identifiers aligned with ``y_true`` for
        cluster bootstrap resampling. When ``None``, individual rows are resampled.
    n_bootstrap : int, optional
        Number of bootstrap replicates (``>= 10``). Defaults to ``1000``.
    ci_level : float, optional
        Confidence interval level strictly in ``(0.0, 1.0)``. Defaults to ``0.95``.
    seed : int, optional
        Deterministic NumPy random seed. Defaults to ``0``.

    Returns
    -------
    PairedBrierDiffResult
        Observed Brier scores, difference ``brier_a - brier_b``, percentile CI,
        Phipson-Smyth two-sided p-value, and replicate counts (zero raw patient IDs).
    """
    y = _validate_binary_labels_1d(y_true, name="y_true", require_both_classes=False)
    pa = _validate_unit_probs_1d(probs_a, "probs_a", expected_len=int(y.size))
    pb = _validate_unit_probs_1d(probs_b, "probs_b", expected_len=int(y.size))
    n_boot, ci_val, seed_int = _validate_bootstrap_options(n_bootstrap, ci_level, seed)
    n_samples = int(y.size)
    cluster_indices, n_clusters, clustered = _prepare_bootstrap_clusters(n_samples, patient_ids)

    yf = y.astype(np.float64)
    sq_err_a = (pa - yf) ** 2
    sq_err_b = (pb - yf) ** 2
    sq_diff = sq_err_a - sq_err_b
    brier_a = float(np.mean(sq_err_a))
    brier_b = float(np.mean(sq_err_b))
    delta_obs = float(brier_a - brier_b)

    rng = np.random.default_rng(seed_int)
    deltas: list[float] = []
    for _ in range(n_boot):
        idx = _draw_bootstrap_indices(rng, cluster_indices, n_clusters, clustered)
        deltas.append(float(np.mean(sq_diff[idx])))

    n_valid, ci_low, ci_high, p_val = _summarize_bootstrap_deltas(deltas, ci_val)
    return PairedBrierDiffResult(
        brier_a=brier_a,
        brier_b=brier_b,
        delta_brier=delta_obs,
        ci_low=ci_low,
        ci_high=ci_high,
        two_sided_p_value=p_val,
        n_bootstrap=n_boot,
        n_valid_draws=n_valid,
        n_samples=n_samples,
        n_clusters=n_clusters,
        clustered=clustered,
        ci_level=ci_val,
        seed=seed_int,
    )
