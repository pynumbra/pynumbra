# SPDX-License-Identifier: Apache-2.0
"""Representation geometry analysis: reference-fit PCA and Centred Kernel Alignment (CKA)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pynumbra.artifacts.hashing import sha256_array
from pynumbra.core.findings import Finding
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CKAResult",
    "ReferencePCA",
    "fit_reference_pca",
    "linear_cka",
    "rbf_cka",
]


def _validate_2d_finite(name: str, data: ArrayLike, *, min_samples: int = 2) -> NDArray[np.float64]:
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ContractViolationError(f"{name} must be a 2D array (n_samples, n_features).")
    if arr.shape[0] < min_samples or arr.shape[1] < 1:
        raise InputError(
            f"{name} must have at least {min_samples} samples and 1 feature; got shape {arr.shape}."
        )
    if not bool(np.all(np.isfinite(arr))):
        raise InputError(f"{name} contains non-finite values (NaN or Inf).")
    return arr


@dataclass(frozen=True)
class ReferencePCA:
    """Principal component projection fitted strictly on a frozen reference cohort.

    Parameters
    ----------
    n_reference_samples : int
        Number of samples in the reference cohort used to fit PCA.
    n_features : int
        Dimensionality of input feature vectors.
    n_components : int
        Retained principal components (``<= min(n_reference_samples, n_features)``).
    center : bool
        Whether the reference cohort mean was subtracted before SVD.
    mean : numpy.ndarray
        1D reference feature mean of shape ``(n_features,)``.
    components : numpy.ndarray
        Orthonormal principal axes of shape ``(n_components, n_features)`` with
        deterministic sign orientation.
    singular_values : numpy.ndarray
        Top ``n_components`` singular values from reference SVD.
    explained_variance_ratio : numpy.ndarray
        Fraction of reference sample variance explained by each retained component.
    reference_sha256 : str
        Canonical SHA-256 digest of the reference feature matrix.
    """

    n_reference_samples: int
    n_features: int
    n_components: int
    center: bool
    mean: NDArray[np.float64]
    components: NDArray[np.float64]
    singular_values: NDArray[np.float64]
    explained_variance_ratio: NDArray[np.float64]
    reference_sha256: str

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Project candidate features onto the frozen reference principal components."""
        arr = _validate_2d_finite("features", features, min_samples=1)
        if arr.shape[1] != self.n_features:
            raise ContractViolationError(
                f"Expected {self.n_features} features to match ReferencePCA, got {arr.shape[1]}."
            )
        return (arr - self.mean) @ self.components.T

    def reconstruct(self, features: ArrayLike) -> NDArray[np.float64]:
        """Reconstruct features from the retained reference PCA subspace."""
        coords = self.transform(features)
        return coords @ self.components + self.mean

    def reconstruction_error(self, features: ArrayLike) -> NDArray[np.float64]:
        """Compute per-sample Euclidean subspace reconstruction error ``||x - x_hat||_2``."""
        arr = _validate_2d_finite("features", features, min_samples=1)
        recon = self.reconstruct(arr)
        return np.asarray(np.linalg.norm(arr - recon, axis=1), dtype=np.float64)

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize non-sensitive PCA summary metadata without raw patient embeddings."""
        return {
            "n_reference_samples": self.n_reference_samples,
            "n_features": self.n_features,
            "n_components": self.n_components,
            "center": self.center,
            "singular_values": [float(v) for v in self.singular_values],
            "explained_variance_ratio": [float(v) for v in self.explained_variance_ratio],
            "cumulative_variance_ratio": float(np.sum(self.explained_variance_ratio)),
            "reference_sha256": self.reference_sha256,
        }


def fit_reference_pca(
    reference_features: ArrayLike,
    *,
    n_components: int | None = None,
    center: bool = True,
) -> ReferencePCA:
    """Fit PCA via exact SVD strictly on ``reference_features`` to prevent test leakage.

    Parameters
    ----------
    reference_features : array_like
        2D finite reference matrix of shape ``(N_ref, D)`` with ``N_ref >= 2``.
    n_components : int | None, optional
        Number of components to retain (defaults to ``min(N_ref, D)``).
    center : bool, optional
        Subtract column means of ``reference_features`` before SVD (default ``True``).

    Returns
    -------
    ReferencePCA
        Frozen reference subspace with ``transform`` and ``reconstruction_error`` helpers.
    """
    arr = _validate_2d_finite("reference_features", reference_features, min_samples=2)
    n_ref, n_feat = arr.shape
    max_comp = min(n_ref, n_feat)
    k = max_comp if n_components is None else n_components
    if isinstance(k, bool) or not isinstance(k, int) or not (1 <= k <= max_comp):
        raise ContractViolationError(
            f"n_components must be an integer in [1, {max_comp}], got {n_components!r}."
        )

    mean = np.mean(arr, axis=0) if center else np.zeros(n_feat, dtype=np.float64)
    centered = arr - mean
    _u, s_vals, vt = np.linalg.svd(centered, full_matrices=False)

    # Canonicalize component signs by making the largest-magnitude loading positive.
    components = vt[:k].copy()
    for row_idx in range(k):
        max_col = int(np.argmax(np.abs(components[row_idx])))
        if components[row_idx, max_col] < 0.0:
            components[row_idx] *= -1.0

    total_var = float(np.sum((s_vals**2) / (n_ref - 1)))
    if total_var > 0.0:
        evr = ((s_vals[:k] ** 2) / (n_ref - 1)) / total_var
    else:
        evr = np.zeros(k, dtype=np.float64)

    mean.setflags(write=False)
    components.setflags(write=False)
    s_out = s_vals[:k].copy()
    s_out.setflags(write=False)
    evr.setflags(write=False)

    return ReferencePCA(
        n_reference_samples=n_ref,
        n_features=n_feat,
        n_components=k,
        center=center,
        mean=mean,
        components=components,
        singular_values=s_out,
        explained_variance_ratio=evr,
        reference_sha256=sha256_array(arr),
    )


@dataclass(frozen=True)
class CKAResult:
    """Centred Kernel Alignment (CKA) similarity between two paired feature matrices."""

    score: float
    kernel: str
    debiased: bool
    n_samples: int
    dim_x: int
    dim_y: int
    hsic_xy: float
    hsic_xx: float
    hsic_yy: float
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize CKA similarity score, kernel configuration, and findings."""
        return {
            "score": self.score,
            "kernel": self.kernel,
            "debiased": self.debiased,
            "n_samples": self.n_samples,
            "dim_x": self.dim_x,
            "dim_y": self.dim_y,
            "hsic_xy": self.hsic_xy,
            "hsic_xx": self.hsic_xx,
            "hsic_yy": self.hsic_yy,
            "findings": [f.to_dict() for f in self.findings],
        }


def _hsic_biased(gram_k: NDArray[np.float64], gram_l: NDArray[np.float64]) -> float:
    n = gram_k.shape[0]
    k_c = (
        gram_k
        - np.mean(gram_k, axis=0, keepdims=True)
        - np.mean(gram_k, axis=1, keepdims=True)
        + float(np.mean(gram_k))
    )
    l_c = (
        gram_l
        - np.mean(gram_l, axis=0, keepdims=True)
        - np.mean(gram_l, axis=1, keepdims=True)
        + float(np.mean(gram_l))
    )
    return float(np.sum(k_c * l_c) / ((n - 1) ** 2))


def _hsic_debiased(gram_k: NDArray[np.float64], gram_l: NDArray[np.float64]) -> float:
    n = gram_k.shape[0]
    k_t = gram_k.copy()
    l_t = gram_l.copy()
    np.fill_diagonal(k_t, 0.0)
    np.fill_diagonal(l_t, 0.0)
    sum_k = k_t.sum(axis=1)
    sum_l = l_t.sum(axis=1)
    term1 = float(np.sum(k_t * l_t))
    term2 = float(np.sum(sum_k) * np.sum(sum_l)) / ((n - 1) * (n - 2))
    term3 = 2.0 * float(np.dot(sum_k, sum_l)) / (n - 2)
    return (term1 + term2 - term3) / (n * (n - 3))


def _compute_cka(
    x: ArrayLike,
    y: ArrayLike,
    *,
    kernel: str,
    debiased: bool,
    gram_x: NDArray[np.float64],
    gram_y: NDArray[np.float64],
) -> CKAResult:
    arr_x = np.asarray(x, dtype=np.float64)
    arr_y = np.asarray(y, dtype=np.float64)
    hsic_fn = _hsic_debiased if debiased else _hsic_biased
    hsic_xy = hsic_fn(gram_x, gram_y)
    hsic_xx = hsic_fn(gram_x, gram_x)
    hsic_yy = hsic_fn(gram_y, gram_y)

    if hsic_xx <= 0.0 or hsic_yy <= 0.0:
        raise ContractViolationError(
            "Degenerate representation with non-positive self-HSIC; CKA is undefined."
        )
    raw_score = hsic_xy / math.sqrt(hsic_xx * hsic_yy)
    score = float(min(1.0, max(-1.0, raw_score)))
    return CKAResult(
        score=score,
        kernel=kernel,
        debiased=debiased,
        n_samples=arr_x.shape[0],
        dim_x=arr_x.shape[1],
        dim_y=arr_y.shape[1],
        hsic_xy=hsic_xy,
        hsic_xx=hsic_xx,
        hsic_yy=hsic_yy,
    )


def _validate_cka_pair(
    x: ArrayLike,
    y: ArrayLike,
    *,
    debiased: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    min_n = 4 if debiased else 2
    arr_x = _validate_2d_finite("x", x, min_samples=min_n)
    arr_y = _validate_2d_finite("y", y, min_samples=min_n)
    if arr_x.shape[0] != arr_y.shape[0]:
        raise ContractViolationError(
            f"x and y must share the same sample count; got {arr_x.shape[0]} vs {arr_y.shape[0]}."
        )
    return arr_x, arr_y


def linear_cka(
    x: ArrayLike,
    y: ArrayLike,
    *,
    debiased: bool = True,
) -> CKAResult:
    """Compute Linear Centred Kernel Alignment (CKA) between paired representations.

    Supports both classic Kornblith et al. (2019) CKA (``debiased=False``) and
    the Song et al. (2012) / Nguyen et al. (2021) unbiased U-statistic HSIC
    estimator (``debiased=True``), which prevents finite-sample high-dimensional
    score inflation when ``D >> N``.
    """
    arr_x, arr_y = _validate_cka_pair(x, y, debiased=debiased)
    gram_x = arr_x @ arr_x.T
    gram_y = arr_y @ arr_y.T
    return _compute_cka(
        arr_x, arr_y, kernel="linear", debiased=debiased, gram_x=gram_x, gram_y=gram_y
    )


def _rbf_gram(arr: NDArray[np.float64], sigma_fraction: float) -> NDArray[np.float64]:
    sq_norms = np.sum(arr * arr, axis=1, keepdims=True)
    sq_dists = np.maximum(0.0, sq_norms + sq_norms.T - 2.0 * (arr @ arr.T))
    upper = sq_dists[np.triu_indices(arr.shape[0], k=1)]
    pos = upper[upper > 0.0]
    med_sq = float(np.median(pos)) if pos.size > 0 else 1.0
    sigma = sigma_fraction * math.sqrt(med_sq)
    return np.exp(-sq_dists / (2.0 * sigma * sigma))


def rbf_cka(
    x: ArrayLike,
    y: ArrayLike,
    *,
    sigma_fraction: float = 0.5,
    debiased: bool = True,
) -> CKAResult:
    """Compute RBF-kernel Centred Kernel Alignment (CKA) using median-heuristic bandwidth."""
    if (
        isinstance(sigma_fraction, bool)
        or not math.isfinite(sigma_fraction)
        or sigma_fraction <= 0.0
    ):
        raise ContractViolationError(
            f"sigma_fraction must be finite and > 0, got {sigma_fraction}."
        )
    arr_x, arr_y = _validate_cka_pair(x, y, debiased=debiased)
    gram_x = _rbf_gram(arr_x, float(sigma_fraction))
    gram_y = _rbf_gram(arr_y, float(sigma_fraction))
    return _compute_cka(arr_x, arr_y, kernel="rbf", debiased=debiased, gram_x=gram_x, gram_y=gram_y)
