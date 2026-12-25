# SPDX-License-Identifier: Apache-2.0
"""Internal pure-NumPy statistical primitives shared across core and analysis layers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from pynumbra.errors import InputError

__all__ = [
    "binary_predictive_entropy",
    "clip_probabilities",
    "compute_binned_calibration",
    "find_exact_duplicate_columns",
    "fit_calibration_intercept",
    "fit_logistic_recalibration_2d",
    "fit_temperature_scaling",
    "icc_absolute_agreement",
    "logit",
    "min_point_set_distance",
    "point_set_nearest_distances",
    "sigmoid",
    "spearman_rank_correlation",
    "tie_aware_auroc",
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
    order = np.argsort(arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(sorted_vals.size, dtype=np.float64)
    idx = 0
    n = int(sorted_vals.size)
    while idx < n:
        end = idx + 1
        while end < n and sorted_vals[end] == sorted_vals[idx]:
            end += 1
        ranks[order[idx:end]] = 0.5 * ((idx + 1) + end)
        idx = end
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
