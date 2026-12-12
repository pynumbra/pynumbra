# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import Literal

import pytest

from pynumbra.core.splits import CaseRecord, SplitAssignment, group_split_cases
from pynumbra.errors import ContractViolationError


def _make_cohort() -> list[CaseRecord]:
    records: list[CaseRecord] = []
    for patient_idx in range(20):
        label = "recurrence" if patient_idx < 10 else "necrosis"
        n_timepoints = 2 if patient_idx % 2 == 0 else 1
        for tp_idx in range(n_timepoints):
            records.append(
                CaseRecord(
                    case_id=f"case_{patient_idx:03d}_tp{tp_idx}",
                    patient_id=f"pat_{patient_idx:03d}",
                    label=label,
                    timepoint=f"tp{tp_idx:02d}",
                )
            )
    return records


def test_group_split_zero_patient_leakage_and_permutation_invariance() -> None:
    cohort = _make_cohort()
    reversed_cohort = list(reversed(cohort))

    split_a = group_split_cases(
        cohort,
        train_fraction=0.6,
        val_fraction=0.2,
        test_fraction=0.2,
        seed=42,
    )
    split_b = group_split_cases(
        reversed_cohort,
        train_fraction=0.6,
        val_fraction=0.2,
        test_fraction=0.2,
        seed=42,
    )
    split_diff = group_split_cases(
        cohort,
        train_fraction=0.6,
        val_fraction=0.2,
        test_fraction=0.2,
        seed=99,
    )

    assert split_a.digest() == split_b.digest()
    assert split_a.to_dict() == split_b.to_dict()
    assert split_a.digest() != split_diff.digest()

    p_train = split_a.patient_ids("train")
    p_val = split_a.patient_ids("val")
    p_test = split_a.patient_ids("test")
    assert p_train.isdisjoint(p_val)
    assert p_train.isdisjoint(p_test)
    assert p_val.isdisjoint(p_test)
    assert len(p_train) == 12
    assert len(p_val) == 4
    assert len(p_test) == 4
    assert len(split_a.case_ids("train")) + len(split_a.case_ids("val")) + len(
        split_a.case_ids("test")
    ) == len(cohort)


def test_group_split_stratified_preserves_patient_class_balance() -> None:
    cohort = _make_cohort()
    split = group_split_cases(
        cohort,
        train_fraction=0.6,
        val_fraction=0.2,
        test_fraction=0.2,
        seed=7,
        stratify=True,
    )
    assert split.stratified is True
    checks: tuple[tuple[Literal["train", "val", "test"], int], ...] = (
        ("train", 6),
        ("val", 2),
        ("test", 2),
    )
    for split_name, expected_per_class in checks:
        recs = split.records(split_name)
        by_patient = {r.patient_id: r.label for r in recs}
        rec_count = sum(1 for lbl in by_patient.values() if lbl == "recurrence")
        nec_count = sum(1 for lbl in by_patient.values() if lbl == "necrosis")
        assert rec_count == expected_per_class
        assert nec_count == expected_per_class
    summary = split.summary()
    assert summary["train"]["n_patients"] == 12
    assert summary["val"]["n_patients"] == 4
    assert summary["test"]["n_patients"] == 4


def test_group_split_zero_validation_fraction() -> None:
    cohort = [CaseRecord(case_id=f"c_{i}", patient_id=f"p_{i}", label=i % 2) for i in range(10)]
    split = group_split_cases(
        cohort,
        train_fraction=0.8,
        val_fraction=0.0,
        test_fraction=0.2,
        seed=3,
    )
    assert len(split.val) == 0
    assert len(split.patient_ids("train")) == 8
    assert len(split.patient_ids("test")) == 2


def test_split_contract_rejections() -> None:
    with pytest.raises(ContractViolationError, match="patient_id"):
        CaseRecord(case_id="c1", patient_id="John Doe")
    with pytest.raises(ContractViolationError, match="label"):
        CaseRecord(case_id="c1", patient_id="p1", label=True)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="label string"):
        CaseRecord(case_id="c1", patient_id="p1", label="   ")

    r1 = CaseRecord(case_id="c1", patient_id="p1", label=0)
    r2 = CaseRecord(case_id="c2", patient_id="p1", label=0)
    with pytest.raises(ContractViolationError, match="Patient leakage"):
        SplitAssignment(train=(r1,), val=(r2,), test=(), seed=0)

    r_dup = CaseRecord(case_id="c1", patient_id="p2", label=0)
    with pytest.raises(ContractViolationError, match="Duplicate case_id"):
        SplitAssignment(train=(r1,), val=(r_dup,), test=(), seed=0)

    with pytest.raises(ContractViolationError, match="at least one CaseRecord"):
        SplitAssignment(train=(), val=(), test=(), seed=0)

    with pytest.raises(ContractViolationError, match="empty sequence"):
        group_split_cases([])
    with pytest.raises(ContractViolationError, match=r"sum to 1\.0"):
        group_split_cases([r1], train_fraction=0.5, val_fraction=0.2, test_fraction=0.2)
    with pytest.raises(ContractViolationError, match="missing for patient"):
        group_split_cases([CaseRecord(case_id="c1", patient_id="p1", label=None)], stratify=True)

    r_conflict = CaseRecord(case_id="c2", patient_id="p1", label=1)
    with pytest.raises(ContractViolationError, match="consistent label per patient"):
        group_split_cases([r1, r_conflict], stratify=True)
