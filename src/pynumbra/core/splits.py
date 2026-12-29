# SPDX-License-Identifier: Apache-2.0
"""Deterministic, leakage-safe patient-level dataset splitting contracts."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast

import numpy as np

from pynumbra.core.identity import validate_identifier
from pynumbra.errors import ContractViolationError, InputError, MissingMetadataError

__all__ = [
    "CaseRecord",
    "CrossValidationFold",
    "CrossValidationPlan",
    "NestedSplitFold",
    "NestedSplitPlan",
    "SplitAssignment",
    "group_kfold_cases",
    "group_split_cases",
    "leave_site_out_splits",
    "nested_splits",
]

SplitName = Literal["train", "val", "test"]
OuterSplitStrategy = Literal["leave_site_out", "group_kfold"]
_SPLIT_NAMES: tuple[SplitName, ...] = ("train", "val", "test")
_OUTER_STRATEGIES: frozenset[str] = frozenset({"leave_site_out", "group_kfold"})


def _validate_label(label: str | int | None) -> str | int | None:
    if label is None:
        return None
    if isinstance(label, bool):
        raise ContractViolationError("CaseRecord.label must be str, int, or None (not bool).")
    if isinstance(label, int):
        return label
    if label.strip():
        return label
    raise ContractViolationError("CaseRecord.label string must be non-empty.")


def _allocate_counts(n: int, fractions: tuple[float, float, float]) -> tuple[int, int, int]:
    """Allocate ``n`` items across three splits using largest-remainder rounding.

    Splits with a ``0.0`` fraction always receive ``0`` items.
    """
    if n == 0:
        return (0, 0, 0)
    raw = [f * n for f in fractions]
    floors = [0 if f == 0.0 else math.floor(val) for f, val in zip(fractions, raw, strict=True)]
    remainder = n - sum(floors)
    if remainder > 0:
        # Break ties deterministically toward train, then val, then test.
        order = sorted(
            (i for i, f in enumerate(fractions) if f > 0.0),
            key=lambda i: (-(raw[i] - floors[i]), i),
        )
        for idx in order[:remainder]:
            floors[idx] += 1
    return (floors[0], floors[1], floors[2])


@dataclass(frozen=True)
class CaseRecord:
    """Pseudonymous case metadata used for leakage-free patient-grouped splitting.

    Parameters
    ----------
    case_id : str
        Unique pseudonymous case identifier matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
    patient_id : str
        Pseudonymous patient grouping identifier matching the same pattern. All cases
        sharing a ``patient_id`` are assigned together to the same split.
    label : str | int | None, optional
        Optional outcome or class label used when ``stratify=True``.
    timepoint : str | None, optional
        Optional pseudonymous timepoint label.
    lesion_id : str | None, optional
        Optional pseudonymous lesion identifier for multi-lesion cohorts.
    site_id : str | None, optional
        Optional pseudonymous site/institution identifier matching the same pattern,
        required for :func:`leave_site_out_splits`.
    """

    case_id: str
    patient_id: str
    label: str | int | None = None
    timepoint: str | None = None
    lesion_id: str | None = None
    site_id: str | None = None

    def __post_init__(self) -> None:
        """Validate pseudonymous identifiers and optional label type."""
        validate_identifier("case_id", self.case_id)
        validate_identifier("patient_id", self.patient_id)
        if self.timepoint is not None:
            validate_identifier("timepoint", self.timepoint)
        if self.lesion_id is not None:
            validate_identifier("lesion_id", self.lesion_id)
        if self.site_id is not None:
            validate_identifier("site_id", self.site_id)
        object.__setattr__(self, "label", _validate_label(self.label))

    def to_dict(self) -> dict[str, str | int | None]:
        """Serialize the record to a JSON-compatible dictionary."""
        return {
            "case_id": self.case_id,
            "patient_id": self.patient_id,
            "label": self.label,
            "timepoint": self.timepoint,
            "lesion_id": self.lesion_id,
            "site_id": self.site_id,
        }


@dataclass(frozen=True)
class SplitAssignment:
    """Validated patient-grouped train/validation/test split assignment.

    Enforces zero patient overlap and zero duplicate case IDs across splits.

    Parameters
    ----------
    train : tuple[CaseRecord, ...]
        Records assigned to the training split.
    val : tuple[CaseRecord, ...]
        Records assigned to the validation split.
    test : tuple[CaseRecord, ...]
        Records assigned to the held-out test split.
    seed : int
        Random seed used to construct the split.
    stratified : bool, optional
        Whether patient-level label stratification was used. Defaults to ``False``.
    """

    train: tuple[CaseRecord, ...]
    val: tuple[CaseRecord, ...]
    test: tuple[CaseRecord, ...]
    seed: int
    stratified: bool = False

    def __post_init__(self) -> None:
        """Normalize split tuples and enforce zero patient/case leakage."""
        if isinstance(self.seed, bool) or not isinstance(cast(Any, self.seed), int):
            raise ContractViolationError("SplitAssignment.seed must be an integer.")
        normalized: dict[SplitName, tuple[CaseRecord, ...]] = {
            "train": tuple(sorted(self.train, key=lambda r: (r.patient_id, r.case_id))),
            "val": tuple(sorted(self.val, key=lambda r: (r.patient_id, r.case_id))),
            "test": tuple(sorted(self.test, key=lambda r: (r.patient_id, r.case_id))),
        }
        for name, recs in normalized.items():
            object.__setattr__(self, name, recs)

        total = sum(len(recs) for recs in normalized.values())
        if total == 0:
            raise ContractViolationError("SplitAssignment must contain at least one CaseRecord.")

        seen_cases: set[str] = set()
        patient_to_split: dict[str, SplitName] = {}
        leaked_patients: set[str] = set()
        for split_name, recs in normalized.items():
            for rec in recs:
                if rec.case_id in seen_cases:
                    raise ContractViolationError(
                        f"Duplicate case_id {rec.case_id!r} in SplitAssignment."
                    )
                seen_cases.add(rec.case_id)
                prior_split = patient_to_split.get(rec.patient_id)
                if prior_split is not None and prior_split != split_name:
                    leaked_patients.add(rec.patient_id)
                patient_to_split[rec.patient_id] = split_name

        if leaked_patients:
            sample = ", ".join(sorted(leaked_patients)[:5])
            raise ContractViolationError(
                f"Patient leakage detected across splits for {len(leaked_patients)} "
                f"patient(s): {sample}."
            )

    def records(self, split: SplitName) -> tuple[CaseRecord, ...]:
        """Return immutable records for the named split."""
        if split == "train":
            return self.train
        if split == "val":
            return self.val
        if split == "test":
            return self.test
        raise ContractViolationError(f"Unknown split name {split!r}.")

    def patient_ids(self, split: SplitName) -> frozenset[str]:
        """Return the set of unique patient IDs in the named split."""
        return frozenset(rec.patient_id for rec in self.records(split))

    def case_ids(self, split: SplitName) -> tuple[str, ...]:
        """Return ordered case IDs in the named split."""
        return tuple(rec.case_id for rec in self.records(split))

    def summary(self) -> dict[str, dict[str, int]]:
        """Summarize per-split case and patient counts (plus label counts if present)."""
        out: dict[str, dict[str, int]] = {}
        for split in _SPLIT_NAMES:
            recs = self.records(split)
            stats: dict[str, int] = {
                "n_cases": len(recs),
                "n_patients": len({r.patient_id for r in recs}),
            }
            for rec in recs:
                if rec.label is not None:
                    key = f"label:{rec.label}"
                    stats[key] = stats.get(key, 0) + 1
            out[split] = stats
        return out

    def to_dict(self) -> dict[str, Any]:
        """Serialize the split assignment deterministically to a JSON-safe dictionary."""
        return {
            "schema_version": "1.0",
            "seed": self.seed,
            "stratified": self.stratified,
            "splits": {
                split: [rec.to_dict() for rec in self.records(split)] for split in _SPLIT_NAMES
            },
            "summary": self.summary(),
        }

    def digest(self) -> str:
        """Compute deterministic SHA-256 hex digest of the canonical split representation."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def group_split_cases(
    records: Sequence[CaseRecord],
    *,
    train_fraction: float = 0.7,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 0,
    stratify: bool = False,
    patient_stratify_labels: Mapping[str, str | int] | None = None,
) -> SplitAssignment:
    """Split cases into train/val/test without patient-level leakage.

    Records are grouped by ``patient_id`` and sorted canonically before random
    permutation so that permutation of the input ``records`` sequence does not
    alter the resulting assignment for a fixed ``seed``.

    Parameters
    ----------
    records : Sequence[CaseRecord]
        Collection of pseudonymous case records with unique ``case_id`` values.
    train_fraction : float, optional
        Fraction of patients assigned to ``train``. Defaults to ``0.7``.
    val_fraction : float, optional
        Fraction of patients assigned to ``val``. Defaults to ``0.15``.
    test_fraction : float, optional
        Fraction of patients assigned to ``test``. Defaults to ``0.15``.
    seed : int, optional
        Deterministic NumPy random seed. Defaults to ``0``.
    stratify : bool, optional
        Whether to stratify patient groups by label. Requires every record to have
        a non-``None`` label and consistent per-patient labels unless
        ``patient_stratify_labels`` is supplied. Defaults to ``False``.
    patient_stratify_labels : Mapping[str, str | int] | None, optional
        Optional patient-level stratification labels keyed by ``patient_id`` for
        multi-lesion cohorts where lesions within one patient may have different
        lesion-level ``CaseRecord.label`` values. Only valid with ``stratify=True``.

    Returns
    -------
    SplitAssignment
        Validated split assignment with zero patient overlap.
    """
    if not records:
        raise ContractViolationError("Cannot split an empty sequence of CaseRecord items.")
    if isinstance(seed, bool) or not isinstance(cast(Any, seed), int):
        raise ContractViolationError("seed must be an integer.")
    if patient_stratify_labels is not None and not stratify:
        raise ContractViolationError(
            "patient_stratify_labels may only be provided when stratify=True."
        )

    fractions = (float(train_fraction), float(val_fraction), float(test_fraction))
    for name, frac in zip(_SPLIT_NAMES, fractions, strict=True):
        if not math.isfinite(frac) or frac < 0.0 or frac > 1.0:
            raise ContractViolationError(
                f"{name}_fraction must be finite and in [0.0, 1.0], got {frac}."
            )
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ContractViolationError(f"Split fractions must sum to 1.0, got {sum(fractions):.12g}.")

    grouped: dict[str, list[CaseRecord]] = defaultdict(list)
    seen_case_ids: set[str] = set()
    for rec in records:
        if rec.case_id in seen_case_ids:
            raise ContractViolationError(f"Duplicate case_id {rec.case_id!r} in input records.")
        seen_case_ids.add(rec.case_id)
        grouped[rec.patient_id].append(rec)

    rng = np.random.default_rng(seed)
    split_records: dict[SplitName, list[CaseRecord]] = {"train": [], "val": [], "test": []}

    if not stratify:
        sorted_patients = sorted(grouped)
        perm = rng.permutation(len(sorted_patients))
        shuffled_patients = [sorted_patients[int(idx)] for idx in perm]
        n_train, n_val, _n_test = _allocate_counts(len(shuffled_patients), fractions)
        buckets: dict[SplitName, list[str]] = {
            "train": shuffled_patients[:n_train],
            "val": shuffled_patients[n_train : n_train + n_val],
            "test": shuffled_patients[n_train + n_val :],
        }
        for split_name, p_ids in buckets.items():
            for pid in p_ids:
                split_records[split_name].extend(grouped[pid])
    else:
        strata: dict[tuple[str, str], list[str]] = defaultdict(list)
        for pid in sorted(grouped):
            if patient_stratify_labels is not None:
                if pid not in patient_stratify_labels:
                    raise ContractViolationError(
                        f"patient_stratify_labels missing label for patient {pid!r}."
                    )
                label_val = _validate_label(patient_stratify_labels[pid])
                if label_val is None:
                    raise ContractViolationError(
                        f"patient_stratify_labels[{pid!r}] must not be None."
                    )
            else:
                labels = {rec.label for rec in grouped[pid]}
                if None in labels:
                    raise ContractViolationError(
                        f"Stratified splitting requires non-None labels "
                        f"(missing for patient {pid!r})."
                    )
                if len(labels) != 1:
                    raise ContractViolationError(
                        f"Stratified splitting requires one consistent label per patient, "
                        f"but patient {pid!r} has {len(labels)} distinct labels."
                    )
                label_val = next(iter(labels))
            strata[(type(label_val).__name__, str(label_val))].append(pid)

        for stratum_key in sorted(strata):
            pids = sorted(strata[stratum_key])
            perm = rng.permutation(len(pids))
            shuffled = [pids[int(idx)] for idx in perm]
            n_train, n_val, _n_test = _allocate_counts(len(shuffled), fractions)
            split_pids: dict[SplitName, list[str]] = {
                "train": shuffled[:n_train],
                "val": shuffled[n_train : n_train + n_val],
                "test": shuffled[n_train + n_val :],
            }
            for split_name, p_ids in split_pids.items():
                for pid in p_ids:
                    split_records[split_name].extend(grouped[pid])

    return SplitAssignment(
        train=tuple(split_records["train"]),
        val=tuple(split_records["val"]),
        test=tuple(split_records["test"]),
        seed=seed,
        stratified=stratify,
    )


@dataclass(frozen=True, slots=True)
class CrossValidationFold:
    """Single deterministic train/test fold with zero patient-level overlap.

    Parameters
    ----------
    fold_id : str
        Non-empty fold identifier (e.g., ``"fold_0"`` or ``"site_A"``).
    train : tuple[CaseRecord, ...]
        Training records assigned to this fold (sorted canonically).
    test : tuple[CaseRecord, ...]
        Held-out test/validation records assigned to this fold (sorted canonically).
    held_out_site : str | None, optional
        Site identifier held out in this fold for leave-site-out cross-validation.
    """

    fold_id: str
    train: tuple[CaseRecord, ...]
    test: tuple[CaseRecord, ...]
    held_out_site: str | None = None

    def __post_init__(self) -> None:
        """Normalize fold tuples and enforce zero patient or case overlap."""
        if type(self.fold_id) is not str or not self.fold_id.strip():
            raise ContractViolationError("CrossValidationFold.fold_id must be a non-empty string.")
        if self.held_out_site is not None:
            validate_identifier("held_out_site", self.held_out_site)

        train_sorted = tuple(sorted(self.train, key=lambda r: (r.patient_id, r.case_id)))
        test_sorted = tuple(sorted(self.test, key=lambda r: (r.patient_id, r.case_id)))
        if not train_sorted or not test_sorted:
            raise ContractViolationError(
                "CrossValidationFold requires non-empty train and test record tuples."
            )
        object.__setattr__(self, "train", train_sorted)
        object.__setattr__(self, "test", test_sorted)

        seen_cases: set[str] = set()
        for rec in (*train_sorted, *test_sorted):
            if rec.case_id in seen_cases:
                raise ContractViolationError(
                    f"Duplicate case_id {rec.case_id!r} in CrossValidationFold {self.fold_id!r}."
                )
            seen_cases.add(rec.case_id)

        overlap = {r.patient_id for r in train_sorted} & {r.patient_id for r in test_sorted}
        if overlap:
            sample = ", ".join(sorted(overlap)[:5])
            raise ContractViolationError(
                f"Patient leakage detected in CrossValidationFold {self.fold_id!r}: {sample}."
            )

    def train_patient_ids(self) -> frozenset[str]:
        """Return unique patient IDs in the training split."""
        return frozenset(rec.patient_id for rec in self.train)

    def test_patient_ids(self) -> frozenset[str]:
        """Return unique patient IDs in the held-out test split."""
        return frozenset(rec.patient_id for rec in self.test)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fold identifiers and counts to a JSON-safe dictionary."""
        return {
            "fold_id": self.fold_id,
            "held_out_site": self.held_out_site,
            "n_train": len(self.train),
            "n_test": len(self.test),
            "train_case_ids": [rec.case_id for rec in self.train],
            "test_case_ids": [rec.case_id for rec in self.test],
        }


@dataclass(frozen=True, slots=True)
class CrossValidationPlan:
    """Deterministic collection of patient-grouped K-fold or leave-site-out folds.

    Parameters
    ----------
    strategy : str
        Split strategy identifier (e.g., ``"group_kfold"`` or ``"leave_site_out"``).
    folds : tuple[CrossValidationFold, ...]
        Ordered non-empty tuple of validated folds.
    seed : int | None, optional
        Random seed used when constructing randomized folds, or ``None`` for
        deterministic site-partitioned plans.
    stratified : bool, optional
        Whether patient-level label stratification was applied. Defaults to ``False``.
    """

    strategy: str
    folds: tuple[CrossValidationFold, ...]
    seed: int | None = None
    stratified: bool = False

    def __post_init__(self) -> None:
        """Validate strategy name, fold tuple, and optional integer seed."""
        if type(self.strategy) is not str or not self.strategy.strip():
            raise ContractViolationError("CrossValidationPlan.strategy must be a non-empty string.")
        folds_tuple = tuple(self.folds)
        if not folds_tuple:
            raise ContractViolationError("CrossValidationPlan must contain at least one fold.")
        if self.seed is not None and (
            isinstance(self.seed, bool) or not isinstance(cast(Any, self.seed), int)
        ):
            raise ContractViolationError("CrossValidationPlan.seed must be an integer or None.")
        object.__setattr__(self, "folds", folds_tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the cross-validation plan deterministically to JSON."""
        return {
            "strategy": self.strategy,
            "seed": self.seed,
            "stratified": self.stratified,
            "folds": [fold.to_dict() for fold in self.folds],
        }

    def digest(self) -> str:
        """Compute deterministic SHA-256 hex digest of the canonical plan representation."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def group_kfold_cases(
    records: Sequence[CaseRecord],
    *,
    n_splits: int = 5,
    seed: int = 0,
    stratify: bool = False,
    patient_stratify_labels: Mapping[str, str | int] | None = None,
) -> CrossValidationPlan:
    """Build deterministic patient-grouped K-fold cross-validation splits.

    Guarantees zero patient overlap between ``train`` and ``test`` in every fold
    and an exact partition of all input cases across the ``test`` folds. Grouping
    and sorting are canonical so permuting ``records`` does not alter the plan for
    a fixed ``seed``.

    Parameters
    ----------
    records : Sequence[CaseRecord]
        Non-empty collection of pseudonymous case records with unique ``case_id`` values.
    n_splits : int, optional
        Number of folds (``>= 2``). Defaults to ``5``.
    seed : int, optional
        Deterministic NumPy random seed. Defaults to ``0``.
    stratify : bool, optional
        Whether to stratify patient groups across folds by label. Defaults to ``False``.
    patient_stratify_labels : Mapping[str, str | int] | None, optional
        Optional patient-level stratification labels keyed by ``patient_id``.
        Only valid when ``stratify=True``.

    Returns
    -------
    CrossValidationPlan
        Validated K-fold plan with zero patient leakage.
    """
    if not records:
        raise InputError("Cannot construct K-fold splits from an empty sequence of records.")
    if isinstance(n_splits, bool) or not isinstance(cast(Any, n_splits), int) or n_splits < 2:
        raise ContractViolationError(f"n_splits must be an integer >= 2, got {n_splits!r}.")
    if isinstance(seed, bool) or not isinstance(cast(Any, seed), int):
        raise ContractViolationError("seed must be an integer.")
    if patient_stratify_labels is not None and not stratify:
        raise ContractViolationError(
            "patient_stratify_labels may only be provided when stratify=True."
        )

    by_patient: dict[str, list[CaseRecord]] = defaultdict(list)
    seen_cases: set[str] = set()
    for rec in records:
        if rec.case_id in seen_cases:
            raise ContractViolationError(f"Duplicate case_id {rec.case_id!r} in input records.")
        seen_cases.add(rec.case_id)
        by_patient[rec.patient_id].append(rec)

    patients = sorted(by_patient.keys())
    if len(patients) < n_splits:
        raise InputError(f"Need at least {n_splits} unique patients; got {len(patients)}.")

    rng = np.random.default_rng(seed)
    fold_patients: list[list[str]] = [[] for _ in range(n_splits)]

    if stratify:
        strata: dict[tuple[str, str], list[str]] = defaultdict(list)
        for pid in patients:
            if patient_stratify_labels is not None:
                if pid not in patient_stratify_labels:
                    raise ContractViolationError(
                        f"patient_stratify_labels missing label for patient {pid!r}."
                    )
                label_val = _validate_label(patient_stratify_labels[pid])
                if label_val is None:
                    raise ContractViolationError(
                        f"patient_stratify_labels[{pid!r}] must not be None."
                    )
            else:
                labels = {rec.label for rec in by_patient[pid]}
                if None in labels:
                    raise ContractViolationError(
                        f"Stratified K-fold requires non-None labels (missing for patient {pid!r})."
                    )
                if len(labels) != 1:
                    raise ContractViolationError(
                        f"Stratified K-fold requires one consistent label per patient, "
                        f"but patient {pid!r} has {len(labels)} distinct labels."
                    )
                label_val = next(iter(labels))
            strata[(type(label_val).__name__, str(label_val))].append(pid)

        fold_cursor = 0
        for stratum_key in sorted(strata.keys()):
            pids = sorted(strata[stratum_key])
            if len(pids) < n_splits:
                raise InputError(
                    f"Stratum {stratum_key[1]!r} has only {len(pids)} unique patients; "
                    f"need >= {n_splits}."
                )
            perm = rng.permutation(len(pids))
            for idx in perm:
                fold_patients[fold_cursor % n_splits].append(pids[int(idx)])
                fold_cursor += 1
    else:
        perm = rng.permutation(len(patients))
        for k, idx in enumerate(perm):
            fold_patients[k % n_splits].append(patients[int(idx)])

    folds: list[CrossValidationFold] = []
    for k in range(n_splits):
        val_set = set(fold_patients[k])
        train_recs = tuple(rec for rec in records if rec.patient_id not in val_set)
        test_recs = tuple(rec for rec in records if rec.patient_id in val_set)
        folds.append(CrossValidationFold(fold_id=f"fold_{k}", train=train_recs, test=test_recs))

    return CrossValidationPlan(
        strategy="group_kfold",
        folds=tuple(folds),
        seed=seed,
        stratified=stratify,
    )


def leave_site_out_splits(
    records: Sequence[CaseRecord],
    *,
    min_test_cases: int = 1,
) -> CrossValidationPlan:
    """Build strict leave-site-out cross-validation splits with zero patient leakage.

    Requires every record to carry a non-empty ``site_id`` and explicitly rejects
    any cohort in which the same ``patient_id`` appears under more than one site.

    Parameters
    ----------
    records : Sequence[CaseRecord]
        Non-empty collection of pseudonymous case records with ``site_id`` populated.
    min_test_cases : int, optional
        Minimum number of cases required for a site to be emitted as a held-out fold.
        Defaults to ``1``.

    Returns
    -------
    CrossValidationPlan
        Deterministic leave-site-out plan with zero patient overlap across sites.
    """
    if not records:
        raise InputError("Cannot construct leave-site-out splits from an empty sequence.")
    if (
        isinstance(min_test_cases, bool)
        or not isinstance(cast(Any, min_test_cases), int)
        or min_test_cases < 1
    ):
        raise ContractViolationError(
            f"min_test_cases must be an integer >= 1, got {min_test_cases!r}."
        )

    seen_cases: set[str] = set()
    missing_sites: list[str] = []
    patient_sites: dict[str, set[str]] = defaultdict(set)
    for rec in records:
        if rec.case_id in seen_cases:
            raise ContractViolationError(f"Duplicate case_id {rec.case_id!r} in input records.")
        seen_cases.add(rec.case_id)
        if rec.site_id is None or not rec.site_id.strip():
            missing_sites.append(rec.case_id)
        else:
            patient_sites[rec.patient_id].add(rec.site_id)

    if missing_sites:
        raise MissingMetadataError(
            attribute="site_id",
            n_files=len(missing_sites),
            message=(
                f"{len(missing_sites)} case(s) are missing required site_id for leave-site-out CV."
            ),
        )

    leaked_patients = sorted(pid for pid, site_set in patient_sites.items() if len(site_set) > 1)
    if leaked_patients:
        sample = ", ".join(leaked_patients[:5])
        raise ContractViolationError(
            f"Patient(s) appear across multiple sites, violating zero-leakage LSO contract: "
            f"{sample}."
        )

    sites = sorted({rec.site_id for rec in records if rec.site_id is not None})
    if len(sites) < 2:
        raise InputError(f"Leave-site-out CV requires >= 2 distinct sites; got {len(sites)}.")

    folds: list[CrossValidationFold] = []
    for site in sites:
        test_recs = tuple(rec for rec in records if rec.site_id == site)
        train_recs = tuple(rec for rec in records if rec.site_id != site)
        if len(test_recs) < min_test_cases or not train_recs:
            continue
        folds.append(
            CrossValidationFold(
                fold_id=f"site_{site}",
                train=train_recs,
                test=test_recs,
                held_out_site=site,
            )
        )

    if not folds:
        raise InputError(f"No site met min_test_cases={min_test_cases}.")

    return CrossValidationPlan(
        strategy="leave_site_out",
        folds=tuple(folds),
        seed=None,
        stratified=False,
    )


@dataclass(frozen=True, slots=True)
class NestedSplitFold:
    """Single outer CV fold paired with a leak-free inner CV plan over ``outer_train``.

    Enforces canonical sorting by ``(patient_id, case_id)``, unique case IDs,
    zero patient overlap across ``outer_train``/``outer_test``, exact case-ID
    containment of every inner fold inside ``outer_train``, and zero patient
    overlap between any inner fold and ``outer_test``.

    Parameters
    ----------
    fold_id : str
        Non-empty outer fold identifier (e.g., ``"site_SiteA"`` or ``"fold_0"``).
    outer_train : tuple[CaseRecord, ...]
        Outer training records sorted canonically by ``(patient_id, case_id)``.
    outer_test : tuple[CaseRecord, ...]
        Outer held-out test records sorted canonically by ``(patient_id, case_id)``.
    inner_plan : CrossValidationPlan
        Validated inner cross-validation plan constructed strictly from ``outer_train``.
    held_out_site : str | None, optional
        Held-out site identifier when the outer strategy is ``"leave_site_out"``.
    """

    fold_id: str
    outer_train: tuple[CaseRecord, ...]
    outer_test: tuple[CaseRecord, ...]
    inner_plan: CrossValidationPlan
    held_out_site: str | None = None

    def __post_init__(self) -> None:
        """Normalize outer tuples and enforce strict outer/inner leakage isolation."""
        if type(self.fold_id) is not str or not self.fold_id.strip():
            raise ContractViolationError("NestedSplitFold.fold_id must be a non-empty string.")
        if self.held_out_site is not None:
            validate_identifier("held_out_site", self.held_out_site)
        if not isinstance(cast(Any, self.inner_plan), CrossValidationPlan):
            raise ContractViolationError(
                "NestedSplitFold.inner_plan must be a CrossValidationPlan instance."
            )

        train_sorted = tuple(sorted(self.outer_train, key=lambda r: (r.patient_id, r.case_id)))
        test_sorted = tuple(sorted(self.outer_test, key=lambda r: (r.patient_id, r.case_id)))
        if not train_sorted or not test_sorted:
            raise ContractViolationError(
                "NestedSplitFold requires non-empty outer_train and outer_test record tuples."
            )
        object.__setattr__(self, "outer_train", train_sorted)
        object.__setattr__(self, "outer_test", test_sorted)

        seen_cases: set[str] = set()
        for rec in (*train_sorted, *test_sorted):
            if rec.case_id in seen_cases:
                raise ContractViolationError(
                    f"Duplicate case_id {rec.case_id!r} in NestedSplitFold {self.fold_id!r}."
                )
            seen_cases.add(rec.case_id)

        outer_train_patients = {r.patient_id for r in train_sorted}
        outer_test_patients = {r.patient_id for r in test_sorted}
        overlap = outer_train_patients & outer_test_patients
        if overlap:
            sample = ", ".join(sorted(overlap)[:5])
            raise ContractViolationError(
                f"Outer patient leakage detected in NestedSplitFold {self.fold_id!r}: {sample}."
            )

        outer_train_cases = {r.case_id for r in train_sorted}
        for inner_fold in self.inner_plan.folds:
            inner_cases = {r.case_id for r in (*inner_fold.train, *inner_fold.test)}
            if inner_cases != outer_train_cases:
                missing = len(outer_train_cases - inner_cases)
                extra = len(inner_cases - outer_train_cases)
                raise ContractViolationError(
                    f"Inner fold {inner_fold.fold_id!r} in NestedSplitFold {self.fold_id!r} "
                    f"does not exactly match outer_train cases (missing={missing}, extra={extra})."
                )
            inner_patients = inner_fold.train_patient_ids() | inner_fold.test_patient_ids()
            inner_leak = inner_patients & outer_test_patients
            if inner_leak:
                sample = ", ".join(sorted(inner_leak)[:5])
                raise ContractViolationError(
                    f"Inner fold {inner_fold.fold_id!r} leaks outer_test patient(s) in "
                    f"NestedSplitFold {self.fold_id!r}: {sample}."
                )

    def outer_train_patient_ids(self) -> frozenset[str]:
        """Return unique pseudonymous patient IDs in the outer training split."""
        return frozenset(rec.patient_id for rec in self.outer_train)

    def outer_test_patient_ids(self) -> frozenset[str]:
        """Return unique pseudonymous patient IDs in the outer held-out test split."""
        return frozenset(rec.patient_id for rec in self.outer_test)

    def to_dict(self) -> dict[str, Any]:
        """Serialize fold structure and counts strictly to JSON without raw patient IDs."""
        return {
            "fold_id": self.fold_id,
            "held_out_site": self.held_out_site,
            "n_outer_train": len(self.outer_train),
            "n_outer_test": len(self.outer_test),
            "n_outer_train_patients": len(self.outer_train_patient_ids()),
            "n_outer_test_patients": len(self.outer_test_patient_ids()),
            "outer_train_case_ids": [rec.case_id for rec in self.outer_train],
            "outer_test_case_ids": [rec.case_id for rec in self.outer_test],
            "inner_plan": self.inner_plan.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class NestedSplitPlan:
    """Deterministic collection of leakage-free nested cross-validation folds.

    Parameters
    ----------
    outer_strategy : Literal["leave_site_out", "group_kfold"]
        Outer splitting strategy.
    folds : tuple[NestedSplitFold, ...]
        Non-empty ordered tuple of validated outer folds with inner CV plans.
    n_inner_splits : int
        Number of inner patient-grouped CV folds (``>= 2``).
    seed : int, optional
        Base integer random seed used to derive deterministic outer and inner seeds.
        Defaults to ``0``.
    inner_strategy : str, optional
        Inner CV strategy name. Defaults to ``"group_kfold"``.
    n_outer_splits : int | None, optional
        Number of outer folds (``>= 2``) when ``outer_strategy == "group_kfold"``,
        or ``None`` when ``outer_strategy == "leave_site_out"``.
    stratified : bool, optional
        Whether patient-level label stratification was applied. Defaults to ``False``.
    """

    outer_strategy: OuterSplitStrategy
    folds: tuple[NestedSplitFold, ...]
    n_inner_splits: int
    seed: int = 0
    inner_strategy: str = "group_kfold"
    n_outer_splits: int | None = None
    stratified: bool = False

    def __post_init__(self) -> None:
        """Validate strategy names, split counts, seed, and fold tuple."""
        if type(self.outer_strategy) is not str or self.outer_strategy not in _OUTER_STRATEGIES:
            raise ContractViolationError(
                "NestedSplitPlan.outer_strategy must be 'leave_site_out' or 'group_kfold', "
                f"got {self.outer_strategy!r}."
            )
        if type(self.inner_strategy) is not str or not self.inner_strategy.strip():
            raise ContractViolationError(
                "NestedSplitPlan.inner_strategy must be a non-empty string."
            )
        if (
            isinstance(self.n_inner_splits, bool)
            or not isinstance(cast(Any, self.n_inner_splits), int)
            or self.n_inner_splits < 2
        ):
            raise ContractViolationError(
                "NestedSplitPlan.n_inner_splits must be an integer >= 2, "
                f"got {self.n_inner_splits!r}."
            )
        if self.outer_strategy == "group_kfold":
            if (
                self.n_outer_splits is None
                or isinstance(self.n_outer_splits, bool)
                or not isinstance(cast(Any, self.n_outer_splits), int)
                or self.n_outer_splits < 2
            ):
                raise ContractViolationError(
                    "NestedSplitPlan.n_outer_splits must be an integer >= 2 when "
                    f"outer_strategy='group_kfold', got {self.n_outer_splits!r}."
                )
        elif self.n_outer_splits is not None:
            raise ContractViolationError(
                "NestedSplitPlan.n_outer_splits must be None when "
                f"outer_strategy='leave_site_out', got {self.n_outer_splits!r}."
            )
        if isinstance(self.seed, bool) or not isinstance(cast(Any, self.seed), int):
            raise ContractViolationError(
                f"NestedSplitPlan.seed must be an integer, got {self.seed!r}."
            )
        if type(self.stratified) is not bool:
            raise ContractViolationError("NestedSplitPlan.stratified must be a boolean.")

        folds_tuple = tuple(self.folds)
        if not folds_tuple:
            raise ContractViolationError("NestedSplitPlan must contain at least one fold.")
        for fold in folds_tuple:
            if not isinstance(cast(Any, fold), NestedSplitFold):
                raise ContractViolationError(
                    "NestedSplitPlan.folds entries must be NestedSplitFold instances."
                )
            if len(fold.inner_plan.folds) != self.n_inner_splits:
                raise ContractViolationError(
                    f"NestedSplitFold {fold.fold_id!r} inner_plan has "
                    f"{len(fold.inner_plan.folds)} fold(s); expected "
                    f"n_inner_splits={self.n_inner_splits}."
                )
        if self.outer_strategy == "group_kfold" and len(folds_tuple) != self.n_outer_splits:
            raise ContractViolationError(
                f"NestedSplitPlan has {len(folds_tuple)} outer fold(s); expected "
                f"n_outer_splits={self.n_outer_splits} when outer_strategy='group_kfold'."
            )
        object.__setattr__(self, "folds", folds_tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the nested CV plan strictly to JSON without raw patient IDs."""
        return {
            "outer_strategy": self.outer_strategy,
            "inner_strategy": self.inner_strategy,
            "n_outer_splits": self.n_outer_splits,
            "n_inner_splits": self.n_inner_splits,
            "seed": self.seed,
            "stratified": self.stratified,
            "folds": [fold.to_dict() for fold in self.folds],
        }

    def digest(self) -> str:
        """Compute deterministic SHA-256 hex digest of the canonical nested plan JSON."""
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _derive_inner_seed(base_seed: int, outer_fold_id: str) -> int:
    """Derive a deterministic, order-independent 31-bit inner CV seed."""
    raw = hashlib.sha256(f"{base_seed}:{outer_fold_id}".encode()).digest()
    return int.from_bytes(raw[:4], byteorder="big", signed=False) & 0x7FFFFFFF


def nested_splits(
    records: Sequence[CaseRecord],
    *,
    outer_strategy: OuterSplitStrategy = "leave_site_out",
    n_outer_splits: int = 5,
    n_inner_splits: int = 5,
    stratify: bool = False,
    patient_stratify_labels: Mapping[str, str | int] | None = None,
    seed: int = 0,
) -> NestedSplitPlan:
    """Build deterministic, permutation-invariant, leakage-free nested CV splits.

    Constructs either strict leave-site-out (``"leave_site_out"``) or
    patient-grouped K-fold (``"group_kfold"``) outer splits, then builds an inner
    patient-grouped K-fold plan strictly within each outer training split using a
    deterministic seed derived from ``sha256(f"{seed}:{outer_fold.fold_id}")``.

    Parameters
    ----------
    records : Sequence[CaseRecord]
        Non-empty collection of pseudonymous case records with unique ``case_id`` values.
    outer_strategy : Literal["leave_site_out", "group_kfold"], optional
        Outer validation strategy. Defaults to ``"leave_site_out"``.
    n_outer_splits : int, optional
        Number of outer folds (``>= 2``), validated and used when
        ``outer_strategy == "group_kfold"``. Stored as ``None`` under
        ``"leave_site_out"``. Defaults to ``5``.
    n_inner_splits : int, optional
        Number of inner patient-grouped CV folds (``>= 2``). Defaults to ``5``.
    stratify : bool, optional
        Whether to stratify patients by label in inner folds (and outer folds under
        ``"group_kfold"``). Defaults to ``False``.
    patient_stratify_labels : Mapping[str, str | int] | None, optional
        Optional patient-level stratification labels keyed by ``patient_id``.
        Only valid when ``stratify=True``.
    seed : int, optional
        Base integer random seed for deterministic outer and inner splitting.
        Defaults to ``0``.

    Returns
    -------
    NestedSplitPlan
        Validated nested cross-validation plan with zero outer/inner patient leakage.
    """
    if type(outer_strategy) is not str or outer_strategy not in _OUTER_STRATEGIES:
        raise ContractViolationError(
            f"outer_strategy must be 'leave_site_out' or 'group_kfold', got {outer_strategy!r}."
        )
    if (
        isinstance(n_inner_splits, bool)
        or not isinstance(cast(Any, n_inner_splits), int)
        or n_inner_splits < 2
    ):
        raise ContractViolationError(
            f"n_inner_splits must be an integer >= 2, got {n_inner_splits!r}."
        )
    if isinstance(seed, bool) or not isinstance(cast(Any, seed), int):
        raise ContractViolationError(f"seed must be an integer, got {seed!r}.")
    if type(stratify) is not bool:
        raise ContractViolationError("stratify must be a boolean.")
    if patient_stratify_labels is not None and not stratify:
        raise ContractViolationError(
            "patient_stratify_labels may only be provided when stratify=True."
        )
    if not records:
        raise InputError("Cannot construct nested splits from an empty sequence of records.")

    if outer_strategy == "group_kfold":
        if (
            isinstance(n_outer_splits, bool)
            or not isinstance(cast(Any, n_outer_splits), int)
            or n_outer_splits < 2
        ):
            raise ContractViolationError(
                f"n_outer_splits must be an integer >= 2, got {n_outer_splits!r}."
            )
        outer_plan = group_kfold_cases(
            records,
            n_splits=n_outer_splits,
            seed=seed,
            stratify=stratify,
            patient_stratify_labels=patient_stratify_labels,
        )
        plan_n_outer_splits: int | None = n_outer_splits
    else:
        outer_plan = leave_site_out_splits(records)
        plan_n_outer_splits = None

    nested_folds: list[NestedSplitFold] = []
    for outer_fold in outer_plan.folds:
        inner_seed = _derive_inner_seed(seed, outer_fold.fold_id)
        inner_pat_labels: dict[str, str | int] | None = None
        if patient_stratify_labels is not None:
            train_pats = outer_fold.train_patient_ids()
            missing = sorted(train_pats - set(patient_stratify_labels.keys()))
            if missing:
                raise ContractViolationError(
                    f"patient_stratify_labels missing label for patient {missing[0]!r}."
                )
            inner_pat_labels = {pid: patient_stratify_labels[pid] for pid in sorted(train_pats)}

        inner_plan = group_kfold_cases(
            outer_fold.train,
            n_splits=n_inner_splits,
            seed=inner_seed,
            stratify=stratify,
            patient_stratify_labels=inner_pat_labels,
        )
        nested_folds.append(
            NestedSplitFold(
                fold_id=outer_fold.fold_id,
                outer_train=outer_fold.train,
                outer_test=outer_fold.test,
                inner_plan=inner_plan,
                held_out_site=outer_fold.held_out_site,
            )
        )

    return NestedSplitPlan(
        outer_strategy=outer_strategy,
        folds=tuple(nested_folds),
        n_inner_splits=n_inner_splits,
        seed=seed,
        inner_strategy="group_kfold",
        n_outer_splits=plan_n_outer_splits,
        stratified=stratify,
    )
