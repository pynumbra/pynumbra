# SPDX-License-Identifier: Apache-2.0
"""Framework-independent tabular, radiomic, multi-omic, and multimodal case contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core._metrics import find_exact_duplicate_columns
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import ContractViolationError, GeometryError, InputError

__all__ = ["CombatParameters", "FeatureTable", "MultimodalCase"]


def _empty_units() -> dict[str, str]:
    return {}


def _empty_images() -> dict[str, SpatialImage]:
    return {}


def _empty_tables() -> dict[str, FeatureTable]:
    return {}


def _require_nonempty_unique_strings(label: str, values: Sequence[str]) -> tuple[str, ...]:
    items = tuple(values)
    if not items:
        raise ContractViolationError(f"{label} must contain at least one entry.")
    for item in items:
        if type(item) is not str or not item.strip():
            raise ContractViolationError(f"All entries in {label} must be non-empty strings.")
    if len(set(items)) != len(items):
        raise ContractViolationError(f"{label} must not contain duplicate entries: {items!r}.")
    return items


@dataclass(frozen=True)
class CombatParameters:
    """Fitted Empirical Bayes ComBat location/scale harmonization parameters.

    Parameters
    ----------
    feature_names : tuple[str, ...]
        Ordered, unique non-empty feature names matching the fitted matrix columns.
    grand_mean : numpy.ndarray
        1D finite array of per-feature grand means estimated on the training subset.
    pooled_std : numpy.ndarray
        1D finite strictly positive array of per-feature pooled standard deviations.
    gamma_star : Mapping[str, numpy.ndarray]
        Mapping from batch label to 1D finite Empirical Bayes location shift array.
    delta_star : Mapping[str, numpy.ndarray]
        Mapping from batch label to 1D finite strictly positive Empirical Bayes scale array.
    """

    feature_names: tuple[str, ...]
    grand_mean: NDArray[np.float64]
    pooled_std: NDArray[np.float64]
    gamma_star: Mapping[str, NDArray[np.float64]]
    delta_star: Mapping[str, NDArray[np.float64]]

    def __post_init__(self) -> None:
        """Validate shapes, finiteness, batch parity, and freeze internal arrays/mappings."""
        names = _require_nonempty_unique_strings(
            "CombatParameters.feature_names", self.feature_names
        )
        object.__setattr__(self, "feature_names", names)
        expected = (len(names),)

        gm = np.array(self.grand_mean, dtype=np.float64, copy=True)
        ps = np.array(self.pooled_std, dtype=np.float64, copy=True)
        if gm.shape != expected or ps.shape != expected:
            raise ContractViolationError(
                f"grand_mean and pooled_std must have shape {expected}, "
                f"got {gm.shape} and {ps.shape}."
            )
        if not np.all(np.isfinite(gm)) or not np.all(np.isfinite(ps)):
            raise ContractViolationError(
                "grand_mean and pooled_std must contain only finite values."
            )
        if np.any(ps <= 0.0):
            raise ContractViolationError("pooled_std entries must be strictly positive.")
        gm.flags.writeable = False
        ps.flags.writeable = False
        object.__setattr__(self, "grand_mean", gm)
        object.__setattr__(self, "pooled_std", ps)

        gamma_keys = set(self.gamma_star.keys())
        delta_keys = set(self.delta_star.keys())
        if not gamma_keys or gamma_keys != delta_keys:
            raise ContractViolationError(
                "gamma_star and delta_star must be non-empty mappings with identical batch keys."
            )

        frozen_g: dict[str, NDArray[np.float64]] = {}
        frozen_d: dict[str, NDArray[np.float64]] = {}
        for k in sorted(gamma_keys):
            if type(k) is not str or not k.strip():
                raise ContractViolationError(
                    "CombatParameters batch keys must be non-empty strings."
                )
            g_arr = np.array(self.gamma_star[k], dtype=np.float64, copy=True)
            d_arr = np.array(self.delta_star[k], dtype=np.float64, copy=True)
            if g_arr.shape != expected or d_arr.shape != expected:
                raise ContractViolationError(
                    f"gamma_star[{k!r}] and delta_star[{k!r}] must have shape {expected}, "
                    f"got {g_arr.shape} and {d_arr.shape}."
                )
            if not np.all(np.isfinite(g_arr)) or not np.all(np.isfinite(d_arr)):
                raise ContractViolationError(
                    f"gamma_star[{k!r}] and delta_star[{k!r}] must contain only finite values."
                )
            if np.any(d_arr <= 0.0):
                raise ContractViolationError(
                    f"delta_star[{k!r}] entries must be strictly positive."
                )
            g_arr.flags.writeable = False
            d_arr.flags.writeable = False
            frozen_g[k] = g_arr
            frozen_d[k] = d_arr
        object.__setattr__(self, "gamma_star", MappingProxyType(frozen_g))
        object.__setattr__(self, "delta_star", MappingProxyType(frozen_d))

    def transform(self, table: FeatureTable, batches: Sequence[str]) -> FeatureTable:
        """Apply frozen training ComBat parameters to ``table`` without refitting.

        Fitting ComBat globally across pooled train and test cohorts leaks held-out
        distribution information (grand mean, pooled variance, and Empirical Bayes
        shrinkage priors) into training folds, inducing cross-validation leakage.
        Use :meth:`transform` (or :meth:`FeatureTable.apply_combat`) to apply
        training-fitted parameters out of sample while rejecting unseen batch labels.

        Parameters
        ----------
        table : FeatureTable
            Held-out or training feature matrix with columns matching ``feature_names``.
        batches : Sequence[str]
            Non-empty batch/site label per row of ``table``; every label must exist
            in ``gamma_star`` / ``delta_star``.

        Returns
        -------
        FeatureTable
            Harmonized feature table with preserved units, ``NaN`` missingness, and
            appended ``ProcessingStep`` lineage.
        """
        if not isinstance(cast(Any, table), FeatureTable):
            raise ContractViolationError("CombatParameters.transform requires a FeatureTable.")
        return table.apply_combat(self, batches)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fitted ComBat parameters to a JSON-compatible dictionary."""
        return {
            "feature_names": list(self.feature_names),
            "grand_mean": self.grand_mean.tolist(),
            "pooled_std": self.pooled_std.tolist(),
            "batches": sorted(self.gamma_star.keys()),
            "gamma_star": {k: v.tolist() for k, v in sorted(self.gamma_star.items())},
            "delta_star": {k: v.tolist() for k, v in sorted(self.delta_star.items())},
        }


@dataclass(frozen=True, eq=False)
class FeatureTable:
    """Typed clinical, radiomic, or multi-omic feature matrix with explicit missingness.

    Missing entries are stored explicitly as ``np.nan`` rather than being coerced
    to ``0.0``, and standardization parameters may be fit strictly on a training
    index subset to prevent train/validation/test leakage.

    Parameters
    ----------
    modality : str
        Non-empty modality or omic assay identifier (e.g., ``"clinical"``,
        ``"radiomics"``, ``"mutations"``, ``"transcriptomics"``).
    sample_ids : Sequence[str]
        Unique pseudonymous sample identifiers matching rows of ``values``.
    patient_ids : Sequence[str]
        Pseudonymous patient identifiers aligned one-to-one with ``sample_ids``.
    feature_names : Sequence[str]
        Unique feature column names matching columns of ``values``.
    values : array_like
        2D numeric array of shape ``(n_samples, n_features)`` converted to
        read-only ``float64``. Missing values must be ``np.nan``; infinities
        are rejected.
    units : Mapping[str, str], optional
        Optional physical or assay units keyed by feature name.
    lineage : tuple[ProcessingStep, ...], optional
        Ordered preprocessing steps recorded for this feature table.
    """

    modality: str
    sample_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    feature_names: tuple[str, ...]
    values: NDArray[np.float64]
    units: Mapping[str, str] = field(default_factory=_empty_units)
    lineage: tuple[ProcessingStep, ...] = ()

    def __post_init__(self) -> None:
        """Validate identifiers, 2D shape, finite values (allowing NaN), and units."""
        if type(self.modality) is not str or not self.modality.strip():
            raise ContractViolationError("FeatureTable.modality must be a non-empty string.")
        object.__setattr__(self, "modality", self.modality.strip())

        sample_ids = _require_nonempty_unique_strings("FeatureTable.sample_ids", self.sample_ids)
        object.__setattr__(self, "sample_ids", sample_ids)

        patient_ids = tuple(self.patient_ids)
        if len(patient_ids) != len(sample_ids):
            raise ContractViolationError(
                f"FeatureTable.patient_ids length ({len(patient_ids)}) must match "
                f"sample_ids length ({len(sample_ids)})."
            )
        for pid in patient_ids:
            if type(pid) is not str or not pid.strip():
                raise ContractViolationError(
                    "All entries in FeatureTable.patient_ids must be non-empty strings."
                )
        object.__setattr__(self, "patient_ids", patient_ids)

        feature_names = _require_nonempty_unique_strings(
            "FeatureTable.feature_names", self.feature_names
        )
        object.__setattr__(self, "feature_names", feature_names)

        try:
            arr = np.array(self.values, dtype=np.float64, copy=True)
        except (TypeError, ValueError) as exc:
            raise ContractViolationError(
                f"FeatureTable.values must be convertible to float64: {exc}"
            ) from exc

        expected_shape = (len(sample_ids), len(feature_names))
        if arr.ndim != 2 or arr.shape != expected_shape:
            raise ContractViolationError(
                f"FeatureTable.values must have shape {expected_shape}, got {arr.shape}."
            )
        if np.isinf(arr).any():
            raise ContractViolationError(
                "FeatureTable.values must not contain infinite values (+/-inf); "
                "use np.nan for missingness."
            )
        arr.flags.writeable = False
        object.__setattr__(self, "values", arr)

        feature_set = set(feature_names)
        normalized_units: dict[str, str] = {}
        for k, v in self.units.items():
            if k not in feature_set:
                raise ContractViolationError(
                    f"FeatureTable.units references unknown feature '{k}'."
                )
            if type(v) is not str or not v.strip():
                raise ContractViolationError(
                    f"FeatureTable.units value for '{k}' must be a non-empty string."
                )
            normalized_units[k] = v.strip()
        object.__setattr__(self, "units", MappingProxyType(normalized_units))

        lineage = tuple(self.lineage)
        for step in lineage:
            if not isinstance(cast(Any, step), ProcessingStep):
                raise ContractViolationError(
                    "All items in FeatureTable.lineage must be ProcessingStep instances."
                )
        object.__setattr__(self, "lineage", lineage)

    @property
    def n_samples(self) -> int:
        """Number of sample rows in this feature table."""
        return len(self.sample_ids)

    @property
    def n_features(self) -> int:
        """Number of feature columns in this feature table."""
        return len(self.feature_names)

    def missing_mask(self) -> NDArray[np.bool_]:
        """Return a boolean matrix (``True`` where ``values`` is ``np.nan``)."""
        return np.isnan(self.values)

    def missing_fraction_by_feature(self) -> dict[str, float]:
        """Return per-feature fraction of missing (``NaN``) observations in ``[0, 1]``."""
        mask = np.isnan(self.values)
        fractions = np.asarray(np.mean(mask, axis=0), dtype=np.float64)
        return {name: float(fractions[idx]) for idx, name in enumerate(self.feature_names)}

    def subset_samples(self, sample_ids: Sequence[str]) -> FeatureTable:
        """Return a new :class:`FeatureTable` containing ``sample_ids`` in requested order."""
        requested = _require_nonempty_unique_strings("sample_ids", sample_ids)
        index_by_id = {sid: idx for idx, sid in enumerate(self.sample_ids)}
        indices: list[int] = []
        for sid in requested:
            if sid not in index_by_id:
                raise ContractViolationError(
                    f"Unknown sample_id '{sid}' requested for FeatureTable '{self.modality}'."
                )
            indices.append(index_by_id[sid])

        sub_values = self.values[indices, :]
        sub_patients = tuple(self.patient_ids[idx] for idx in indices)
        step = ProcessingStep(
            name="tabular.subset_samples",
            parameters={"n_samples": len(indices)},
        )
        return FeatureTable(
            modality=self.modality,
            sample_ids=requested,
            patient_ids=sub_patients,
            feature_names=self.feature_names,
            values=sub_values,
            units=dict(self.units),
            lineage=(*self.lineage, step),
        )

    def select_features(self, feature_names: Sequence[str]) -> FeatureTable:
        """Return a new :class:`FeatureTable` with a subset/reordering of features."""
        requested = _require_nonempty_unique_strings("feature_names", feature_names)
        col_by_name = {name: idx for idx, name in enumerate(self.feature_names)}
        indices: list[int] = []
        for name in requested:
            if name not in col_by_name:
                raise ContractViolationError(
                    f"Unknown feature '{name}' requested for FeatureTable '{self.modality}'."
                )
            indices.append(col_by_name[name])

        sub_values = self.values[:, indices]
        sub_units = {name: self.units[name] for name in requested if name in self.units}
        step = ProcessingStep(
            name="tabular.select_features",
            parameters={"feature_names": list(requested)},
        )
        return FeatureTable(
            modality=self.modality,
            sample_ids=self.sample_ids,
            patient_ids=self.patient_ids,
            feature_names=requested,
            values=sub_values,
            units=sub_units,
            lineage=(*self.lineage, step),
        )

    def standardize(
        self,
        *,
        fit_indices: Sequence[int] | None = None,
        mean: NDArray[np.float64] | Sequence[float] | None = None,
        std: NDArray[np.float64] | Sequence[float] | None = None,
    ) -> tuple[FeatureTable, NDArray[np.float64], NDArray[np.float64]]:
        """Z-score standardize features without train/test leakage while preserving ``NaN``.

        Either provide pre-computed ``mean`` and ``std`` vectors (fitted on a
        training cohort) OR provide ``fit_indices`` identifying training rows in
        this table (defaulting to all rows if all optional arguments are ``None``).

        Parameters
        ----------
        fit_indices : Sequence[int] | None, optional
            Row indices from which to estimate per-feature mean and population
            standard deviation (``ddof=0``). Mutually exclusive with ``mean``/``std``.
        mean : array_like | None, optional
            Pre-computed feature means of shape ``(n_features,)``.
        std : array_like | None, optional
            Pre-computed feature standard deviations of shape ``(n_features,)``.

        Returns
        -------
        tuple[FeatureTable, numpy.ndarray, numpy.ndarray]
            ``(standardized_table, fitted_mean, fitted_std)`` with ``NaN`` entries
            preserved as ``NaN`` (no silent zero imputation).
        """
        has_external = mean is not None or std is not None
        if fit_indices is not None and has_external:
            raise ContractViolationError("Pass either fit_indices OR (mean, std), not both.")
        if (mean is None) != (std is None):
            raise ContractViolationError("Both mean and std must be provided together.")

        if mean is not None and std is not None:
            mean_arr = np.array(mean, dtype=np.float64, copy=True)
            std_arr = np.array(std, dtype=np.float64, copy=True)
            expected = (self.n_features,)
            if mean_arr.shape != expected or std_arr.shape != expected:
                raise ContractViolationError(
                    f"mean and std must have shape {expected}, got "
                    f"{mean_arr.shape} and {std_arr.shape}."
                )
            if not np.all(np.isfinite(mean_arr)) or not np.all(np.isfinite(std_arr)):
                raise ContractViolationError("mean and std must be finite.")
            if np.any(std_arr < 0.0):
                raise ContractViolationError("std entries must be non-negative.")
            fit_count: int | None = None
        else:
            if fit_indices is None:
                idx_list = list(range(self.n_samples))
            else:
                idx_list: list[int] = []
                for idx in fit_indices:
                    raw_idx: Any = idx
                    if type(raw_idx) is bool or not isinstance(raw_idx, int | np.integer):
                        raise ContractViolationError(
                            f"fit_indices must contain integers, got {type(raw_idx).__name__}."
                        )
                    idx_int = int(cast(int, raw_idx))
                    if idx_int < 0 or idx_int >= self.n_samples:
                        raise ContractViolationError(
                            f"fit_indices entry {idx_int} is out of bounds for "
                            f"{self.n_samples} samples."
                        )
                    idx_list.append(idx_int)
                if not idx_list:
                    raise ContractViolationError("fit_indices must not be empty.")

            fit_subset = self.values[idx_list, :]
            all_missing_cols = [
                name
                for name, col_nan in zip(
                    self.feature_names, np.all(np.isnan(fit_subset), axis=0), strict=True
                )
                if bool(col_nan)
            ]
            if all_missing_cols:
                raise ContractViolationError(
                    "Cannot standardize feature(s) with zero observed values in fit subset: "
                    f"{all_missing_cols}."
                )
            mean_arr = np.nanmean(fit_subset, axis=0)
            std_arr = np.nanstd(fit_subset, axis=0, ddof=0)
            fit_count = len(idx_list)

        zero_variance = [
            name
            for name, sigma in zip(self.feature_names, std_arr, strict=True)
            if float(sigma) == 0.0
        ]
        safe_std = np.where(std_arr == 0.0, 1.0, std_arr)
        standardized = (self.values - mean_arr) / safe_std

        mean_arr.flags.writeable = False
        std_arr.flags.writeable = False

        step = ProcessingStep(
            name="tabular.standardize",
            parameters={
                "fit_sample_count": fit_count,
                "zero_variance_features": zero_variance,
            },
        )
        new_table = FeatureTable(
            modality=self.modality,
            sample_ids=self.sample_ids,
            patient_ids=self.patient_ids,
            feature_names=self.feature_names,
            values=standardized,
            units=dict(self.units),
            lineage=(*self.lineage, step),
        )
        return new_table, mean_arr, std_arr

    def deduplicate_features(
        self,
        *,
        atol: float = 1e-10,
    ) -> tuple[FeatureTable, tuple[tuple[str, ...], ...]]:
        """Drop exact duplicate feature columns while preserving first-seen canonical columns.

        Aligned ``NaN`` entries are treated as equal across columns. Units are
        retained for kept features, and a ``tabular.deduplicate_features``
        :class:`ProcessingStep` is appended to lineage.

        Parameters
        ----------
        atol : float, optional
            Non-negative absolute tolerance (with ``rtol=0.0``) for comparing finite
            column entries. Defaults to ``1e-10``.

        Returns
        -------
        tuple[FeatureTable, tuple[tuple[str, ...], ...]]
            Pair ``(deduplicated_table, duplicate_groups)`` where ``duplicate_groups``
            lists each group of two or more identical columns in first-seen order.
        """
        raw_atol: Any = atol
        if isinstance(raw_atol, bool | np.bool_) or not isinstance(
            raw_atol, int | float | np.integer | np.floating
        ):
            raise ContractViolationError(
                f"atol must be a finite non-negative real scalar, got {atol!r}."
            )
        tol = float(raw_atol.item() if isinstance(raw_atol, np.generic) else raw_atol)
        if not math.isfinite(tol) or tol < 0.0:
            raise ContractViolationError(
                f"atol must be a finite non-negative real scalar, got {atol!r}."
            )

        dup_map, dup_groups = find_exact_duplicate_columns(
            self.values, self.feature_names, atol=tol
        )
        keep_indices = [idx for idx, name in enumerate(self.feature_names) if name not in dup_map]
        keep_names = tuple(self.feature_names[idx] for idx in keep_indices)
        dropped_names = [name for name in self.feature_names if name in dup_map]
        kept_units = {name: self.units[name] for name in keep_names if name in self.units}

        step = ProcessingStep(
            name="tabular.deduplicate_features",
            parameters={
                "atol": tol,
                "n_features_before": self.n_features,
                "n_features_after": len(keep_names),
                "n_duplicate_groups": len(dup_groups),
                "dropped_features": dropped_names,
            },
        )
        dedup_table = FeatureTable(
            modality=self.modality,
            sample_ids=self.sample_ids,
            patient_ids=self.patient_ids,
            feature_names=keep_names,
            values=self.values[:, keep_indices],
            units=kept_units,
            lineage=(*self.lineage, step),
        )
        return dedup_table, dup_groups

    def apply_combat(
        self,
        parameters: CombatParameters,
        batches: Sequence[str],
    ) -> FeatureTable:
        """Apply previously fitted :class:`CombatParameters` without refitting.

        Applies frozen training-set Empirical Bayes location/scale parameters to
        held-out rows without inspecting held-out cohort statistics, avoiding
        the cross-validation leakage caused by global train+test ComBat fitting.
        Unseen batch labels are rejected explicitly with
        :class:`~pynumbra.errors.ContractViolationError`.

        Parameters
        ----------
        parameters : CombatParameters
            Parameters fitted strictly on a training subset.
        batches : Sequence[str]
            Non-empty batch/site label per row of this table.

        Returns
        -------
        FeatureTable
            Harmonized feature table with preserved ``NaN`` entries and lineage.
        """
        if not isinstance(cast(Any, parameters), CombatParameters):
            raise ContractViolationError(
                "FeatureTable.apply_combat requires a CombatParameters instance."
            )
        harmonized, _ = self.combat_harmonize(batches, parameters=parameters)
        return harmonized

    def combat_harmonize(
        self,
        batches: Sequence[str],
        *,
        fit_indices: Sequence[int] | None = None,
        parameters: CombatParameters | None = None,
        n_iter: int = 15,
    ) -> tuple[FeatureTable, CombatParameters]:
        """Apply leakage-free Empirical Bayes ComBat location/scale harmonization.

        Either fit ComBat batch location/scale parameters on ``fit_indices``
        (defaulting to all rows if both ``fit_indices`` and ``parameters`` are
        ``None``) OR apply previously fitted ``parameters`` to held-out samples.
        Preserves ``NaN`` missingness without silent zero imputation.

        Note that fitting ComBat globally across pooled train and test rows
        induces cross-validation leakage because held-out observations influence
        the grand mean, pooled variance, and Empirical Bayes shrinkage priors
        used inside training folds. Always fit on training rows only and apply
        to held-out cohorts via ``parameters=...``, :meth:`apply_combat`, or
        :meth:`CombatParameters.transform`.
        """
        if fit_indices is not None and parameters is not None:
            raise ContractViolationError(
                "Pass either fit_indices OR parameters to combat_harmonize, not both."
            )
        if type(n_iter) is bool or n_iter < 1:
            raise ContractViolationError(f"n_iter must be an integer >= 1, got {n_iter}.")

        batch_list = [str(b).strip() for b in batches]
        if len(batch_list) != self.n_samples:
            raise ContractViolationError(
                f"batches length ({len(batch_list)}) must match n_samples ({self.n_samples})."
            )
        if any(not b for b in batch_list):
            raise ContractViolationError("All entries in batches must be non-empty strings.")
        batch_arr = np.array(batch_list, dtype=object)

        if parameters is None:
            idx_list: list[int] = []
            if fit_indices is None:
                idx_list = list(range(self.n_samples))
            else:
                for idx in fit_indices:
                    raw_idx: Any = idx
                    if type(raw_idx) is bool or not isinstance(raw_idx, int | np.integer):
                        raise ContractViolationError(
                            f"fit_indices must contain integers, got {type(raw_idx).__name__}."
                        )
                    idx_int = int(cast(int, raw_idx))
                    if idx_int < 0 or idx_int >= self.n_samples:
                        raise ContractViolationError(
                            f"fit_indices entry {idx_int} is out of bounds for "
                            f"{self.n_samples} samples."
                        )
                    idx_list.append(idx_int)
                if not idx_list:
                    raise ContractViolationError("fit_indices must not be empty.")

            fit_vals = self.values[idx_list, :]
            fit_batches = batch_arr[idx_list]
            if np.any(np.all(np.isnan(fit_vals), axis=0)):
                raise ContractViolationError(
                    "Cannot fit ComBat with a feature that is entirely NaN in fit_indices."
                )

            grand_mean = np.nanmean(fit_vals, axis=0)
            pooled_std = np.maximum(np.nanstd(fit_vals, axis=0, ddof=1), 1e-6)
            z_fit = (fit_vals - grand_mean) / pooled_std

            gamma_star: dict[str, NDArray[np.float64]] = {}
            delta_star: dict[str, NDArray[np.float64]] = {}
            unique_fit_batches = sorted({str(cast(str, b)) for b in fit_batches.tolist()})
            for b_name in unique_fit_batches:
                b_mask = fit_batches == b_name
                zb = z_fit[b_mask]
                n_obs = np.sum(~np.isnan(zb), axis=0).astype(np.float64)
                if np.any(n_obs < 2):
                    raise ContractViolationError(
                        f"ComBat batch {b_name!r} requires at least 2 finite observations per "
                        "feature in the fit subset."
                    )
                g_hat = np.asarray(np.nanmean(zb, axis=0), dtype=np.float64)
                d_hat = np.maximum(
                    np.asarray(np.nanvar(zb, axis=0, ddof=1), dtype=np.float64), 1e-4
                )

                g_bar = float(np.mean(g_hat))
                tau2 = max(
                    float(np.var(g_hat, ddof=1)) if len(g_hat) > 1 else 1e-4,
                    1e-4,
                )
                m_v = float(np.mean(d_hat))
                s2_v = max(
                    float(np.var(d_hat, ddof=1)) if len(d_hat) > 1 else 1e-4,
                    1e-4,
                )
                lam = (m_v**2) / s2_v + 2.0
                theta = m_v * (lam - 1.0)

                g_cur = g_hat.copy()
                d_cur = d_hat.copy()
                for _ in range(n_iter):
                    denom = n_obs * tau2 + d_cur
                    g_cur = (n_obs * tau2 * g_hat + d_cur * g_bar) / denom
                    ss = np.nansum((zb - g_cur) ** 2, axis=0)
                    d_cur = (theta + 0.5 * ss) / (0.5 * n_obs + lam - 1.0)
                gamma_star[b_name] = np.array(g_cur, dtype=np.float64, copy=True)
                delta_star[b_name] = np.maximum(d_cur, 1e-4)
            params = CombatParameters(
                feature_names=self.feature_names,
                grand_mean=grand_mean,
                pooled_std=pooled_std,
                gamma_star=gamma_star,
                delta_star=delta_star,
            )
            fit_count: int | None = len(idx_list)
        else:
            if parameters.feature_names != self.feature_names:
                raise ContractViolationError(
                    "CombatParameters.feature_names do not match FeatureTable.feature_names."
                )
            params = parameters
            fit_count = None

        z_all = (self.values - params.grand_mean) / params.pooled_std
        z_adj = z_all.copy()
        for b_name in sorted(set(batch_list)):
            if b_name not in params.gamma_star:
                raise ContractViolationError(
                    f"Unseen batch {b_name!r} in combat_harmonize; "
                    f"fitted batches: {sorted(params.gamma_star)}."
                )
            mask = batch_arr == b_name
            z_adj[mask] = (z_all[mask] - params.gamma_star[b_name]) / np.sqrt(
                params.delta_star[b_name]
            )
        harmonized = z_adj * params.pooled_std + params.grand_mean

        step = ProcessingStep(
            name="tabular.combat_harmonize",
            parameters={
                "fit_sample_count": fit_count,
                "batches": sorted(set(batch_list)),
                "n_iter": n_iter,
            },
        )
        new_table = FeatureTable(
            modality=self.modality,
            sample_ids=self.sample_ids,
            patient_ids=self.patient_ids,
            feature_names=self.feature_names,
            values=harmonized,
            units=dict(self.units),
            lineage=(*self.lineage, step),
        )
        return new_table, params

    def summary(self) -> dict[str, Any]:
        """Return a sanitized metadata summary without sample or patient identifiers."""
        return {
            "modality": self.modality,
            "n_samples": self.n_samples,
            "n_features": self.n_features,
            "missing_fraction": float(np.mean(np.isnan(self.values), dtype=np.float64)),
            "n_lineage_steps": len(self.lineage),
        }

    @classmethod
    def from_column_mapping(
        cls,
        columns: Mapping[str, Sequence[Any] | NDArray[Any]],
        *,
        sample_id_col: str,
        feature_cols: Sequence[str],
        patient_id_col: str | None = None,
        modality: str = "tabular",
        units: Mapping[str, str] | None = None,
        lineage: Sequence[ProcessingStep] = (),
    ) -> FeatureTable:
        """Construct a :class:`FeatureTable` from a columnar mapping without ``pandas``.

        Missing feature entries (``None`` or ``np.nan``) are preserved explicitly
        as ``np.nan``. Boolean arrays/values, non-numeric strings, and infinite
        values are rejected loudly.

        Parameters
        ----------
        columns : Mapping[str, Sequence | numpy.ndarray]
            Column-oriented mapping where every referenced column is 1D with
            identical non-zero length.
        sample_id_col : str
            Key containing unique non-empty sample identifier strings.
        feature_cols : Sequence[str]
            Ordered non-empty unique keys defining feature columns.
        patient_id_col : str | None, optional
            Optional key containing non-empty patient identifier strings. When
            omitted, defaults to ``sample_id_col``.
        modality : str, optional
            Modality identifier stored on the resulting table. Defaults to ``"tabular"``.
        units : Mapping[str, str] | None, optional
            Optional physical or assay units keyed by feature name.
        lineage : Sequence[ProcessingStep], optional
            Optional preprocessing lineage steps to attach.

        Returns
        -------
        FeatureTable
            Validated immutable feature table with read-only ``float64`` matrix.
        """
        raw_columns: Any = columns
        if not isinstance(raw_columns, Mapping):
            raise ContractViolationError("columns must be a mapping from column name to 1D values.")
        if type(sample_id_col) is not str or not sample_id_col.strip():
            raise ContractViolationError("sample_id_col must be a non-empty string.")
        if sample_id_col not in columns:
            raise InputError(f"sample_id_col {sample_id_col!r} not found in columns.")
        if not isinstance(cast(Any, feature_cols), Sequence) or isinstance(
            feature_cols, str | bytes | bytearray
        ):
            raise ContractViolationError(
                "feature_cols must be an ordered sequence of column names."
            )
        feat_names = _require_nonempty_unique_strings("feature_cols", feature_cols)
        for col_name in feat_names:
            if col_name not in columns:
                raise InputError(f"feature column {col_name!r} not found in columns.")
        if patient_id_col is not None:
            if type(patient_id_col) is not str or not patient_id_col.strip():
                raise ContractViolationError("patient_id_col must be a non-empty string or None.")
            if patient_id_col not in columns:
                raise InputError(f"patient_id_col {patient_id_col!r} not found in columns.")

        def _extract_1d(col_key: str) -> list[Any]:
            arr = np.asarray(columns[col_key], dtype=object)
            if arr.ndim != 1:
                raise ContractViolationError(
                    f"Column {col_key!r} must be 1D, got shape {arr.shape}."
                )
            return cast(list[Any], arr.tolist())

        raw_sample_ids = _extract_1d(sample_id_col)
        n_samples = len(raw_sample_ids)
        if n_samples == 0:
            raise ContractViolationError("columns must contain at least one row.")

        def _parse_id_list(col_key: str, raw_vals: list[Any]) -> tuple[str, ...]:
            out: list[str] = []
            for idx, entry in enumerate(raw_vals):
                if entry is None or isinstance(entry, bool | np.bool_):
                    raise ContractViolationError(
                        f"Identifier column {col_key!r} row {idx} must be a non-empty string."
                    )
                text = str(entry).strip()
                if not text:
                    raise ContractViolationError(
                        f"Identifier column {col_key!r} row {idx} must be a non-empty string."
                    )
                out.append(text)
            return tuple(out)

        sample_ids = _parse_id_list(sample_id_col, raw_sample_ids)
        if patient_id_col is None:
            patient_ids = sample_ids
        else:
            raw_patient_ids = _extract_1d(patient_id_col)
            if len(raw_patient_ids) != n_samples:
                raise ContractViolationError(
                    f"Column {patient_id_col!r} length ({len(raw_patient_ids)}) must match "
                    f"sample_id_col length ({n_samples})."
                )
            patient_ids = _parse_id_list(patient_id_col, raw_patient_ids)

        matrix = np.empty((n_samples, len(feat_names)), dtype=np.float64)
        for col_idx, col_name in enumerate(feat_names):
            raw_col = columns[col_name]
            raw_arr = np.asarray(raw_col, dtype=object)
            if raw_arr.ndim != 1 or raw_arr.shape[0] != n_samples:
                raise ContractViolationError(
                    f"Feature column {col_name!r} must be 1D with length {n_samples}, "
                    f"got shape {raw_arr.shape}."
                )
            native_arr = np.asarray(raw_col)
            if np.issubdtype(native_arr.dtype, np.bool_):
                raise ContractViolationError(
                    f"Feature column {col_name!r} must be numeric, not boolean."
                )
            for row_idx, cell in enumerate(cast(list[Any], raw_arr.tolist())):
                if cell is None:
                    matrix[row_idx, col_idx] = np.nan
                    continue
                if isinstance(cell, bool | np.bool_):
                    raise ContractViolationError(
                        f"Feature column {col_name!r} row {row_idx} must be numeric, not boolean."
                    )
                if isinstance(cell, str | bytes | bytearray):
                    raise ContractViolationError(
                        f"Feature column {col_name!r} row {row_idx} must be numeric, not string."
                    )
                try:
                    fval = float(cell)
                except (TypeError, ValueError) as exc:
                    raise ContractViolationError(
                        f"Feature column {col_name!r} row {row_idx} is not numeric: {exc}"
                    ) from exc
                matrix[row_idx, col_idx] = fval

        return cls(
            modality=modality,
            sample_ids=sample_ids,
            patient_ids=patient_ids,
            feature_names=feat_names,
            values=matrix,
            units=dict(units) if units is not None else {},
            lineage=tuple(lineage),
        )

    def to_column_dict(self) -> dict[str, NDArray[Any]]:
        """Export identifiers and feature columns as a fresh dictionary of 1D arrays.

        Returns
        -------
        dict[str, numpy.ndarray]
            Dictionary containing ``"sample_id"``, ``"patient_id"``, and one
            copied ``float64`` 1D array per feature name. Raises
            :class:`~pynumbra.errors.ContractViolationError` if a feature name
            collides with ``"sample_id"`` or ``"patient_id"``.
        """
        reserved = {"sample_id", "patient_id"}
        collisions = sorted(reserved.intersection(self.feature_names))
        if collisions:
            raise ContractViolationError(
                f"Feature name(s) {collisions} collide with reserved keys "
                "('sample_id', 'patient_id')."
            )
        out: dict[str, NDArray[Any]] = {
            "sample_id": np.asarray(self.sample_ids, dtype=object),
            "patient_id": np.asarray(self.patient_ids, dtype=object),
        }
        for idx, name in enumerate(self.feature_names):
            out[name] = self.values[:, idx].copy()
        return out


@dataclass(frozen=True, eq=False)
class MultimodalCase:
    """Multi-modality biomedical case pairing imaging and tabular/multi-omic axes.

    Missing modalities remain explicitly absent rather than being silently
    zero-filled so downstream models and ablation studies can reason over real
    missingness patterns.

    Parameters
    ----------
    case : CaseRef
        Pseudonymous case and optional timepoint identity.
    expected_modalities : Sequence[str]
        Ordered vocabulary of all expected modalities for this study/task
        (e.g., ``("ct", "clinical", "mutations", "transcriptomics")``).
    images : Mapping[str, SpatialImage], optional
        Volumetric imaging modalities present for this case.
    tables : Mapping[str, FeatureTable], optional
        Single-sample (``n_samples == 1``) tabular/radiomic/omic modalities
        present for this case.
    """

    case: CaseRef
    expected_modalities: tuple[str, ...]
    images: Mapping[str, SpatialImage] = field(default_factory=_empty_images)
    tables: Mapping[str, FeatureTable] = field(default_factory=_empty_tables)

    def __post_init__(self) -> None:
        """Validate modality keys, disjointness, and single-case table shape."""
        if not isinstance(cast(Any, self.case), CaseRef):
            raise ContractViolationError("MultimodalCase.case must be a CaseRef instance.")

        expected = _require_nonempty_unique_strings(
            "MultimodalCase.expected_modalities", self.expected_modalities
        )
        object.__setattr__(self, "expected_modalities", expected)
        expected_set = set(expected)

        normalized_images: dict[str, SpatialImage] = {}
        for mod, img in self.images.items():
            if mod not in expected_set:
                raise ContractViolationError(
                    f"Image modality '{mod}' is not in expected_modalities {expected}."
                )
            if not isinstance(cast(Any, img), SpatialImage):
                raise ContractViolationError(
                    f"MultimodalCase.images['{mod}'] must be a SpatialImage instance."
                )
            normalized_images[mod] = img

        normalized_tables: dict[str, FeatureTable] = {}
        for mod, table in self.tables.items():
            if mod not in expected_set:
                raise ContractViolationError(
                    f"Table modality '{mod}' is not in expected_modalities {expected}."
                )
            if mod in normalized_images:
                raise ContractViolationError(
                    f"Modality '{mod}' cannot appear in both images and tables."
                )
            if not isinstance(cast(Any, table), FeatureTable):
                raise ContractViolationError(
                    f"MultimodalCase.tables['{mod}'] must be a FeatureTable instance."
                )
            if table.n_samples != 1:
                raise ContractViolationError(
                    f"MultimodalCase.tables['{mod}'] must represent exactly 1 sample, "
                    f"got {table.n_samples}."
                )
            normalized_tables[mod] = table

        object.__setattr__(self, "images", MappingProxyType(normalized_images))
        object.__setattr__(self, "tables", MappingProxyType(normalized_tables))

    @property
    def present_modalities(self) -> tuple[str, ...]:
        """Expected modalities currently populated in either ``images`` or ``tables``."""
        return tuple(m for m in self.expected_modalities if m in self.images or m in self.tables)

    @property
    def missing_modalities(self) -> tuple[str, ...]:
        """Expected modalities absent from this case."""
        return tuple(
            m for m in self.expected_modalities if m not in self.images and m not in self.tables
        )

    def has_modality(self, name: str) -> bool:
        """Return ``True`` if ``name`` is populated in either ``images`` or ``tables``."""
        return name in self.images or name in self.tables

    def with_ablated_modalities(self, modalities_to_drop: Sequence[str]) -> MultimodalCase:
        """Drop ``modalities_to_drop`` while preserving ``expected_modalities``."""
        drop_set = set(_require_nonempty_unique_strings("modalities_to_drop", modalities_to_drop))
        unknown = sorted(drop_set - set(self.expected_modalities))
        if unknown:
            raise ContractViolationError(
                f"Cannot ablate unknown modalities {unknown}; "
                f"expected one of {self.expected_modalities}."
            )
        return MultimodalCase(
            case=self.case,
            expected_modalities=self.expected_modalities,
            images={k: v for k, v in self.images.items() if k not in drop_set},
            tables={k: v for k, v in self.tables.items() if k not in drop_set},
        )

    def stack_images(
        self,
        modalities: Sequence[str],
        *,
        affine_atol: float = 1e-4,
    ) -> tuple[NDArray[np.float32], SpatialGeometry]:
        """Stack co-registered 3D image modalities into a ``(C, slice, row, column)`` array.

        Validates that every requested modality is present in :attr:`images`
        and shares identical 3D spatial shape, axis order, coordinate system
        (``"LPS"`` or ``"RAS"``), and 4x4 affine matrix (in millimeters) within
        ``affine_atol``.

        Parameters
        ----------
        modalities : Sequence[str]
            Ordered, non-empty, unique image modality names defining the
            channel axis ``0`` order.
        affine_atol : float, optional
            Non-negative finite absolute tolerance (mm) for comparing each
            channel's 4x4 homogeneous affine against channel 0. Defaults to
            ``1e-4``.

        Returns
        -------
        tuple[numpy.ndarray, SpatialGeometry]
            ``(stacked_array, shared_geometry)`` where ``stacked_array`` is a
            contiguous ``float32`` array of shape ``(C, slice, row, column)``
            and ``shared_geometry`` is the validated geometry of channel 0.

        Raises
        ------
        ContractViolationError
            If ``modalities`` is invalid/empty/duplicated, contains an unknown
            or tabular modality, or if ``affine_atol`` is invalid.
        InputError
            If a requested expected image modality is missing from this case.
        GeometryError
            If any modality differs in shape, axes, coordinate system, or
            affine beyond ``affine_atol``.
        """
        if not isinstance(cast(Any, modalities), Sequence) or isinstance(
            modalities, str | bytes | bytearray
        ):
            raise ContractViolationError(
                "modalities must be an ordered sequence of modality names, "
                "not a string, bytes, set, mapping, or generator."
            )
        mods = _require_nonempty_unique_strings("modalities", modalities)

        raw_atol: Any = affine_atol
        if isinstance(raw_atol, bool | np.bool_) or not isinstance(
            raw_atol, int | float | np.integer | np.floating
        ):
            raise ContractViolationError(
                f"affine_atol must be a finite non-negative float, got {affine_atol!r}."
            )
        tol = float(raw_atol.item() if isinstance(raw_atol, np.generic) else raw_atol)
        if not math.isfinite(tol) or tol < 0.0:
            raise ContractViolationError(
                f"affine_atol must be a finite non-negative float, got {affine_atol!r}."
            )

        expected_set = set(self.expected_modalities)
        selected: list[SpatialImage] = []
        for mod in mods:
            if mod not in expected_set:
                raise ContractViolationError(
                    f"Unknown modality '{mod}' requested for stack_images; "
                    f"expected one of {self.expected_modalities}."
                )
            if mod in self.tables:
                raise ContractViolationError(
                    f"Modality '{mod}' is a tabular FeatureTable, not a SpatialImage."
                )
            if mod not in self.images:
                raise InputError(f"Missing image modality '{mod}' in MultimodalCase.")
            selected.append(self.images[mod])

        ref_geom = selected[0].geometry
        arrays: list[NDArray[np.float32]] = [np.asarray(selected[0].array, dtype=np.float32)]
        for mod, img in zip(mods[1:], selected[1:], strict=True):
            other_geom = img.geometry
            if other_geom.shape != ref_geom.shape or other_geom.axes != ref_geom.axes:
                raise GeometryError(
                    f"Modality '{mod}' geometry {(other_geom.shape, other_geom.axes)} does not "
                    f"match '{mods[0]}' {(ref_geom.shape, ref_geom.axes)}."
                )
            if other_geom.coordinate_system != ref_geom.coordinate_system:
                raise GeometryError(
                    f"Modality '{mod}' coordinate_system ({other_geom.coordinate_system}) does "
                    f"not match '{mods[0]}' ({ref_geom.coordinate_system})."
                )
            if not np.allclose(ref_geom.affine, other_geom.affine, atol=tol, rtol=0.0):
                raise GeometryError(
                    f"Modality '{mod}' affine does not align with '{mods[0]}' within {tol:g} mm."
                )
            arrays.append(np.asarray(img.array, dtype=np.float32))

        stacked = np.ascontiguousarray(np.stack(arrays, axis=0), dtype=np.float32)
        return stacked, ref_geom

    def summary(self) -> dict[str, Any]:
        """Return a sanitized summary of modality availability and shapes."""
        return {
            "expected_modalities": list(self.expected_modalities),
            "present_modalities": list(self.present_modalities),
            "missing_modalities": list(self.missing_modalities),
            "image_shapes": {k: list(v.geometry.shape) for k, v in self.images.items()},
            "table_feature_counts": {k: v.n_features for k, v in self.tables.items()},
        }
