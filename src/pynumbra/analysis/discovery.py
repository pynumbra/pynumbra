# SPDX-License-Identifier: Apache-2.0
"""Stability-checked failure mode discovery and patient-clustered metadata enrichment."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from pynumbra.core.findings import Finding
from pynumbra.core.identity import validate_identifier
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "FactorEnrichment",
    "FailureCluster",
    "FailureDiscoveryResult",
    "adjusted_rand_index",
    "discover_failure_modes",
]


def _comb2(n: int) -> int:
    return (n * (n - 1)) // 2


def adjusted_rand_index(labels_a: ArrayLike, labels_b: ArrayLike) -> float:
    """Compute the exact combinatorial Adjusted Rand Index (ARI) in pure NumPy.

    Parameters
    ----------
    labels_a : array_like
        1D integer/hashable cluster labels for the first partition.
    labels_b : array_like
        1D integer/hashable cluster labels for the second partition.

    Returns
    -------
    float
        Adjusted Rand Index bounded above by ``1.0`` (``0.0`` for independent labelings).
    """
    arr_a = np.asarray(labels_a)
    arr_b = np.asarray(labels_b)
    if arr_a.ndim != 1 or arr_b.ndim != 1 or arr_a.shape[0] != arr_b.shape[0]:
        raise ContractViolationError("labels_a and labels_b must be 1D arrays of matching length.")
    n = int(arr_a.shape[0])
    if n < 1:
        raise InputError("labels_a and labels_b must contain at least one element.")
    if n < 2:
        return 1.0

    _, inv_a = np.unique(arr_a, return_inverse=True)
    _, inv_b = np.unique(arr_b, return_inverse=True)
    n_a = int(inv_a.max()) + 1
    n_b = int(inv_b.max()) + 1

    if n_a == 1 and n_b == 1:
        return 1.0

    contingency = np.zeros((n_a, n_b), dtype=np.int64)
    np.add.at(contingency, (inv_a, inv_b), 1)

    sum_comb_ij = sum(_comb2(int(c)) for c in contingency.ravel())
    row_sums = contingency.sum(axis=1)
    col_sums = contingency.sum(axis=0)
    sum_comb_a = sum(_comb2(int(c)) for c in row_sums)
    sum_comb_b = sum(_comb2(int(c)) for c in col_sums)
    total_comb = _comb2(n)

    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_index = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_index - expected
    if denom == 0.0:
        return 1.0 if sum_comb_ij == expected else 0.0
    return float((sum_comb_ij - expected) / denom)


def _kmeans_pp(
    x: NDArray[np.float64],
    n_clusters: int,
    *,
    seed: int,
    n_restarts: int = 3,
    max_iter: int = 50,
) -> NDArray[np.int64]:
    rng = np.random.default_rng(seed)
    n_samples = x.shape[0]
    best_labels = np.zeros(n_samples, dtype=np.int64)
    best_inertia = float("inf")

    for _ in range(n_restarts):
        centers = np.empty((n_clusters, x.shape[1]), dtype=np.float64)
        first = int(rng.integers(0, n_samples, size=1)[0])
        centers[0] = x[first]

        dist_sq = np.sum((x - centers[0]) ** 2, axis=1)
        for c_idx in range(1, n_clusters):
            total_d = float(np.sum(dist_sq))
            if total_d <= 0.0:
                chosen = int(rng.integers(0, n_samples, size=1)[0])
            else:
                cdf = np.cumsum(dist_sq / total_d)
                chosen = min(
                    int(np.searchsorted(cdf, float(rng.random()), side="right")), n_samples - 1
                )
            centers[c_idx] = x[chosen]
            new_d = np.sum((x - centers[c_idx]) ** 2, axis=1)
            dist_sq = np.minimum(dist_sq, new_d)

        labels = np.zeros(n_samples, dtype=np.int64)
        for _it in range(max_iter):
            dists = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            new_labels = np.argmin(dists, axis=1).astype(np.int64)
            new_centers = centers.copy()
            for k in range(n_clusters):
                members = x[new_labels == k]
                if members.shape[0] > 0:
                    new_centers[k] = np.mean(members, axis=0)
                else:
                    farthest = int(np.argmax(np.min(dists, axis=1)))
                    new_centers[k] = x[farthest]
            shift = float(np.max(np.abs(new_centers - centers)))
            centers = new_centers
            labels = new_labels
            if shift <= 1e-9:
                break

        min_dists = np.min(np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
        inertia = float(np.sum(min_dists))
        if inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels

    return best_labels


@dataclass(frozen=True)
class FailureCluster:
    """Summary of one discovered high-error cluster in embedding space."""

    cluster_id: int
    n_cases: int
    n_patients: int
    mean_error: float
    median_error: float
    case_ids: tuple[str, ...]
    centroid: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize cluster summary without exposing raw case embeddings or PHI."""
        return {
            "cluster_id": self.cluster_id,
            "n_cases": self.n_cases,
            "n_patients": self.n_patients,
            "mean_error": self.mean_error,
            "median_error": self.median_error,
            "case_ids": list(self.case_ids),
            "centroid": list(self.centroid),
        }


@dataclass(frozen=True)
class FactorEnrichment:
    """Enrichment statistics linking a cohort factor level to high-error failure status."""

    factor_name: str
    level: str
    n_cases: int
    n_failures: int
    failure_rate: float
    baseline_failure_rate: float
    risk_difference: float
    relative_risk: float | None
    permutation_p_value: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize subgroup enrichment statistics to a strict JSON dictionary."""
        return {
            "factor_name": self.factor_name,
            "level": self.level,
            "n_cases": self.n_cases,
            "n_failures": self.n_failures,
            "failure_rate": self.failure_rate,
            "baseline_failure_rate": self.baseline_failure_rate,
            "risk_difference": self.risk_difference,
            "relative_risk": self.relative_risk,
            "permutation_p_value": self.permutation_p_value,
        }


@dataclass(frozen=True)
class FailureDiscoveryResult:
    """Stability-checked failure discovery clusters and hypothesis-generating enrichments."""

    n_cases: int
    n_patients: int
    n_failure_cases: int
    failure_threshold: float
    n_clusters: int
    clusters: tuple[FailureCluster, ...]
    mean_bootstrap_ari: float
    bootstrap_ari_std: float
    min_stability_ari: float
    stability_passed: bool
    enrichments: tuple[FactorEnrichment, ...]
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize discovery summary, bootstrap ARI stability, and findings."""
        return {
            "n_cases": self.n_cases,
            "n_patients": self.n_patients,
            "n_failure_cases": self.n_failure_cases,
            "failure_threshold": self.failure_threshold,
            "n_clusters": self.n_clusters,
            "clusters": [c.to_dict() for c in self.clusters],
            "mean_bootstrap_ari": self.mean_bootstrap_ari,
            "bootstrap_ari_std": self.bootstrap_ari_std,
            "min_stability_ari": self.min_stability_ari,
            "stability_passed": self.stability_passed,
            "enrichments": [e.to_dict() for e in self.enrichments],
            "findings": [f.to_dict() for f in self.findings],
        }


def discover_failure_modes(
    case_ids: Sequence[str],
    patient_ids: Sequence[str],
    embeddings: ArrayLike,
    error_scores: ArrayLike,
    *,
    metadata_factors: Mapping[str, Sequence[Any]] | None = None,
    failure_quantile: float = 0.75,
    failure_threshold: float | None = None,
    n_clusters: int = 2,
    n_resamples: int = 50,
    min_stability_ari: float = 0.5,
    n_permutations: int = 200,
    seed: int = 0,
) -> FailureDiscoveryResult:
    """Discover failure subgroups with patient-clustered bootstrap ARI stability checks.

    Discovered clusters and factor enrichments are strictly exploratory and
    must be confirmed on an independent locked held-out cohort before claiming
    systematic failure mechanisms.

    Parameters
    ----------
    case_ids : Sequence[str]
        Pseudonymous case identifiers (unique, length ``N``).
    patient_ids : Sequence[str]
        Pseudonymous patient grouping identifiers (length ``N``).
    embeddings : array_like
        2D finite feature/representation array of shape ``(N, D)``.
    error_scores : array_like
        1D finite scalar error scores of shape ``(N,)`` (higher = worse failure).
    metadata_factors : Mapping[str, Sequence[Any]] | None, optional
        Optional clinical/acquisition metadata columns tested for enrichment.
    failure_quantile : float, optional
        Quantile in ``[0, 1)`` defining high-error cases when ``failure_threshold``
        is omitted (default ``0.75``).
    failure_threshold : float | None, optional
        Explicit error cutoff overriding ``failure_quantile``.
    n_clusters : int, optional
        Number of k-means clusters within the failure subset (``>= 2``).
    n_resamples : int, optional
        Number of patient-clustered bootstrap resamples for ARI stability (``>= 5``).
    min_stability_ari : float, optional
        Minimum mean bootstrap ARI required for ``stability_passed`` (default ``0.5``).
    n_permutations : int, optional
        Number of patient-level permutations for factor enrichment p-values.
    seed : int, optional
        Deterministic PRNG seed for k-means++, bootstrap, and permutation sampling.

    Returns
    -------
    FailureDiscoveryResult
        Clusters, bootstrap ARI stability, enrichment statistics, and hypothesis caveat.
    """
    c_ids = [validate_identifier("case_id", cid) for cid in case_ids]
    p_ids = [validate_identifier("patient_id", pid) for pid in patient_ids]
    n_cases = len(c_ids)
    if len(set(c_ids)) != n_cases:
        raise ContractViolationError("case_ids must be unique in discover_failure_modes.")
    if len(p_ids) != n_cases:
        raise ContractViolationError("patient_ids length must match case_ids.")
    if n_cases < 4:
        raise InputError(f"At least 4 cases are required, got {n_cases}.")

    emb = np.asarray(embeddings, dtype=np.float64)
    errs = np.asarray(error_scores, dtype=np.float64)
    if emb.ndim != 2 or emb.shape[0] != n_cases or emb.shape[1] < 1:
        raise ContractViolationError("embeddings must be 2D with shape (len(case_ids), D >= 1).")
    if errs.ndim != 1 or errs.shape[0] != n_cases:
        raise ContractViolationError("error_scores must be 1D with shape (len(case_ids),).")
    if not bool(np.all(np.isfinite(emb))) or not bool(np.all(np.isfinite(errs))):
        raise InputError("embeddings and error_scores must contain only finite values.")

    if isinstance(n_clusters, bool) or n_clusters < 2:
        raise ContractViolationError(f"n_clusters must be >= 2, got {n_clusters}.")
    if isinstance(n_resamples, bool) or n_resamples < 5:
        raise ContractViolationError(f"n_resamples must be >= 5, got {n_resamples}.")
    if not (0.0 <= failure_quantile < 1.0):
        raise ContractViolationError("failure_quantile must lie in [0.0, 1.0).")
    if not (0.0 <= min_stability_ari <= 1.0):
        raise ContractViolationError("min_stability_ari must lie in [0.0, 1.0].")
    if isinstance(n_permutations, bool) or n_permutations < 10:
        raise ContractViolationError("n_permutations must be >= 10.")

    if failure_threshold is None:
        cutoff = float(np.quantile(errs, failure_quantile))
    else:
        if not math.isfinite(failure_threshold):
            raise ContractViolationError("failure_threshold must be finite.")
        cutoff = float(failure_threshold)

    fail_mask = errs >= cutoff
    fail_indices = np.where(fail_mask)[0]
    n_fail = int(fail_indices.size)
    if n_fail < n_clusters:
        raise InputError(
            f"Failure subset size ({n_fail}) is smaller than n_clusters ({n_clusters})."
        )

    emb_fail = emb[fail_indices]
    feat_mean = np.mean(emb_fail, axis=0)
    feat_std = np.std(emb_fail, axis=0)
    feat_std = np.where(feat_std > 1e-12, feat_std, 1.0)
    x_std = (emb_fail - feat_mean) / feat_std

    ref_labels = _kmeans_pp(x_std, n_clusters, seed=seed)

    # Order cluster IDs deterministically by mean error descending.
    raw_clusters = sorted(
        range(n_clusters),
        key=lambda k: (
            -float(np.mean(errs[fail_indices[ref_labels == k]]))
            if np.any(ref_labels == k)
            else 0.0,
            k,
        ),
    )
    remap = {old_k: new_k for new_k, old_k in enumerate(raw_clusters)}
    ref_labels = np.array([remap[int(k)] for k in ref_labels], dtype=np.int64)

    clusters: list[FailureCluster] = []
    for k in range(n_clusters):
        local_idx = np.where(ref_labels == k)[0]
        orig_idx = fail_indices[local_idx]
        c_errs = errs[orig_idx]
        c_pts = {p_ids[int(i)] for i in orig_idx}
        centroid = np.mean(emb[orig_idx], axis=0) if orig_idx.size > 0 else np.zeros(emb.shape[1])
        clusters.append(
            FailureCluster(
                cluster_id=k,
                n_cases=int(orig_idx.size),
                n_patients=len(c_pts),
                mean_error=float(np.mean(c_errs)) if c_errs.size > 0 else 0.0,
                median_error=float(np.median(c_errs)) if c_errs.size > 0 else 0.0,
                case_ids=tuple(sorted(c_ids[int(i)] for i in orig_idx)),
                centroid=tuple(float(v) for v in centroid),
            )
        )

    # Patient-clustered bootstrap ARI stability across failure patients
    pat_to_fail_local: dict[str, list[int]] = defaultdict(list)
    for local_i, orig_i in enumerate(fail_indices):
        pat_to_fail_local[p_ids[int(orig_i)]].append(local_i)
    fail_pats = sorted(pat_to_fail_local.keys())
    rng = np.random.default_rng(seed + 1)

    aris: list[float] = []
    if len(fail_pats) < 2:
        aris = [1.0 if n_fail >= n_clusters else 0.0] * n_resamples
    else:
        for b_idx in range(n_resamples):
            sampled_pos = rng.integers(0, len(fail_pats), size=len(fail_pats))
            boot_rows: list[int] = []
            for sp in sampled_pos:
                boot_rows.extend(pat_to_fail_local[fail_pats[int(sp)]])
            boot_arr = np.asarray(boot_rows, dtype=np.int64)
            unique_rows, first_pos = np.unique(boot_arr, return_index=True)
            if unique_rows.size < n_clusters:
                aris.append(0.0)
                continue
            boot_labels = _kmeans_pp(x_std[boot_arr], n_clusters, seed=seed + 100 + b_idx)
            ari = adjusted_rand_index(ref_labels[unique_rows], boot_labels[first_pos])
            aris.append(ari)

    mean_ari = float(np.mean(aris))
    std_ari = float(np.std(aris))
    stability_passed = mean_ari >= min_stability_ari

    # Patient-clustered permutation test for clinical/technical metadata factors
    enrichments: list[FactorEnrichment] = []
    if metadata_factors is not None:
        all_pat_rows: dict[str, list[int]] = defaultdict(list)
        for idx, pid in enumerate(p_ids):
            all_pat_rows[pid].append(idx)
        uniq_pats = sorted(all_pat_rows.keys())
        pat_row_groups = [all_pat_rows[pid] for pid in uniq_pats]
        pat_fail_groups = [fail_mask[grp] for grp in pat_row_groups]
        baseline_rate = float(np.mean(fail_mask))

        for factor_name in sorted(metadata_factors):
            values = list(metadata_factors[factor_name])
            if len(values) != n_cases:
                raise ContractViolationError(
                    f"metadata_factors[{factor_name!r}] length ({len(values)}) "
                    f"!= n_cases ({n_cases})."
                )
            str_vals = [str(v) for v in values]
            levels = sorted(set(str_vals))
            for lvl in levels:
                lvl_mask = np.array([sv == lvl for sv in str_vals], dtype=bool)
                n_lvl = int(np.sum(lvl_mask))
                n_fail_lvl = int(np.sum(fail_mask & lvl_mask))
                fail_rate = n_fail_lvl / n_lvl
                obs_diff = fail_rate - baseline_rate
                rel_risk = (fail_rate / baseline_rate) if baseline_rate > 0.0 else None

                # Permute factor groups at the patient level when 1:1 or swap patient fail labels
                ge_count = 0
                pat_sizes = np.array([len(g) for g in pat_row_groups], dtype=np.int64)
                pat_lvl_hits = np.array([int(np.sum(lvl_mask[g])) for g in pat_row_groups])
                pat_fail_hits = np.array([float(np.mean(fg)) for fg in pat_fail_groups])
                for _perm in range(n_permutations):
                    perm_order = rng.permutation(len(uniq_pats))
                    perm_fail_lvl = float(np.sum(pat_lvl_hits * pat_fail_hits[perm_order]))
                    perm_rate_lvl = perm_fail_lvl / n_lvl
                    perm_base = float(np.sum(pat_sizes * pat_fail_hits[perm_order])) / n_cases
                    if abs(perm_rate_lvl - perm_base) >= abs(obs_diff) - 1e-12:
                        ge_count += 1
                p_val = (ge_count + 1) / (n_permutations + 1)

                enrichments.append(
                    FactorEnrichment(
                        factor_name=factor_name,
                        level=lvl,
                        n_cases=n_lvl,
                        n_failures=n_fail_lvl,
                        failure_rate=fail_rate,
                        baseline_failure_rate=baseline_rate,
                        risk_difference=obs_diff,
                        relative_risk=rel_risk,
                        permutation_p_value=float(p_val),
                    )
                )

    findings: list[Finding] = [
        Finding(
            code="hypothesis_generating_only",
            severity="info",
            message=(
                "Failure clusters and factor enrichments are exploratory hypotheses requiring "
                "confirmation on an independent locked held-out cohort."
            ),
        )
    ]
    if not stability_passed:
        findings.append(
            Finding(
                code="unstable_failure_clusters",
                severity="warning",
                message=(
                    f"Bootstrap cluster stability mean ARI={mean_ari:.3f} is below "
                    f"min_stability_ari={min_stability_ari:.3f}; avoid over-interpreting subgroups."
                ),
            )
        )

    return FailureDiscoveryResult(
        n_cases=n_cases,
        n_patients=len(set(p_ids)),
        n_failure_cases=n_fail,
        failure_threshold=cutoff,
        n_clusters=n_clusters,
        clusters=tuple(clusters),
        mean_bootstrap_ari=mean_ari,
        bootstrap_ari_std=std_ari,
        min_stability_ari=min_stability_ari,
        stability_passed=stability_passed,
        enrichments=tuple(enrichments),
        findings=tuple(findings),
    )
