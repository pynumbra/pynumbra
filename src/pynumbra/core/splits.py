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
from pynumbra.errors import ContractViolationError

__all__ = ["CaseRecord", "SplitAssignment", "group_split_cases"]

SplitName = Literal["train", "val", "test"]
_SPLIT_NAMES: tuple[SplitName, ...] = ("train", "val", "test")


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
    """

    case_id: str
    patient_id: str
    label: str | int | None = None
    timepoint: str | None = None
    lesion_id: str | None = None

    def __post_init__(self) -> None:
        """Validate pseudonymous identifiers and optional label type."""
        validate_identifier("case_id", self.case_id)
        validate_identifier("patient_id", self.patient_id)
        if self.timepoint is not None:
            validate_identifier("timepoint", self.timepoint)
        if self.lesion_id is not None:
            validate_identifier("lesion_id", self.lesion_id)
        object.__setattr__(self, "label", _validate_label(self.label))

    def to_dict(self) -> dict[str, str | int | None]:
        """Serialize the record to a JSON-compatible dictionary."""
        return {
            "case_id": self.case_id,
            "patient_id": self.patient_id,
            "label": self.label,
            "timepoint": self.timepoint,
            "lesion_id": self.lesion_id,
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
