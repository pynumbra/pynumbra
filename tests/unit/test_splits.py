# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from typing import Literal

import pytest

from pynumbra.core.splits import (
    CaseRecord,
    CrossValidationFold,
    CrossValidationPlan,
    SplitAssignment,
    group_kfold_cases,
    group_split_cases,
    leave_site_out_splits,
)
from pynumbra.errors import ContractViolationError, InputError, MissingMetadataError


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


def _make_multisite_cohort() -> list[CaseRecord]:
    records: list[CaseRecord] = []
    sites = ("SiteA", "SiteB", "SiteC")
    for p_idx in range(30):
        site = sites[p_idx % 3]
        label = 1 if p_idx < 15 else 0
        n_tp = 2 if p_idx % 4 == 0 else 1
        for tp in range(n_tp):
            records.append(
                CaseRecord(
                    case_id=f"ms_{p_idx:03d}_t{tp}",
                    patient_id=f"mp_{p_idx:03d}",
                    label=label,
                    timepoint=f"t{tp}",
                    site_id=site,
                )
            )
    return records


def test_case_record_site_id_and_group_kfold_zero_leakage() -> None:
    cohort = _make_multisite_cohort()
    assert cohort[0].to_dict()["site_id"] == "SiteA"
    assert CaseRecord(case_id="legacy_1", patient_id="lp_1").site_id is None
    with pytest.raises(ContractViolationError, match="site_id"):
        CaseRecord(case_id="bad_site", patient_id="lp_1", site_id="Invalid Site!")

    plan_a = group_kfold_cases(cohort, n_splits=5, seed=13, stratify=True)
    plan_b = group_kfold_cases(list(reversed(cohort)), n_splits=5, seed=13, stratify=True)
    assert isinstance(plan_a, CrossValidationPlan)
    assert plan_a.strategy == "group_kfold"
    assert plan_a.stratified is True
    assert plan_a.digest() == plan_b.digest()
    assert len(plan_a.folds) == 5

    all_case_ids = {rec.case_id for rec in cohort}
    seen_test_ids: list[str] = []
    for fold in plan_a.folds:
        assert isinstance(fold, CrossValidationFold)
        assert fold.train_patient_ids().isdisjoint(fold.test_patient_ids())
        assert fold.held_out_site is None
        seen_test_ids.extend(rec.case_id for rec in fold.test)
        # Every fold gets balanced positive and negative patients (3 each of 15/15).
        by_pat = {rec.patient_id: rec.label for rec in fold.test}
        assert sum(1 for v in by_pat.values() if v == 1) == 3
        assert sum(1 for v in by_pat.values() if v == 0) == 3

    assert len(seen_test_ids) == len(all_case_ids)
    assert set(seen_test_ids) == all_case_ids

    decoded = json.loads(json.dumps(plan_a.to_dict(), allow_nan=False))
    assert decoded["strategy"] == "group_kfold"
    assert len(decoded["folds"]) == 5

    # Unstratified K-fold and explicit patient_stratify_labels both work.
    unstrat = group_kfold_cases(cohort, n_splits=3, seed=7, stratify=False)
    assert len(unstrat.folds) == 3
    pat_labels = {rec.patient_id: (rec.patient_id.endswith("0")) for rec in cohort}
    custom_labels = {pid: ("even" if flag else "odd") for pid, flag in pat_labels.items()}
    # Ensure both strata have >= 3 patients (3 ends in 0: mp_000, mp_010, mp_020).
    custom_plan = group_kfold_cases(
        cohort, n_splits=3, seed=2, stratify=True, patient_stratify_labels=custom_labels
    )
    assert len(custom_plan.folds) == 3


def test_group_kfold_rejections() -> None:
    cohort = _make_multisite_cohort()
    with pytest.raises(InputError, match="empty"):
        group_kfold_cases([])
    with pytest.raises(ContractViolationError, match="n_splits"):
        group_kfold_cases(cohort, n_splits=1)
    with pytest.raises(ContractViolationError, match="n_splits"):
        group_kfold_cases(cohort, n_splits=True)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="seed"):
        group_kfold_cases(cohort, seed=False)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="patient_stratify_labels"):
        group_kfold_cases(cohort, stratify=False, patient_stratify_labels={"mp_000": 1})
    with pytest.raises(ContractViolationError, match="Duplicate case_id"):
        group_kfold_cases([cohort[0], cohort[0]])
    with pytest.raises(InputError, match="unique patients"):
        group_kfold_cases(cohort[:2], n_splits=3)

    small_stratum = [
        CaseRecord(case_id=f"s_{i}", patient_id=f"sp_{i}", label=(0 if i == 0 else 1))
        for i in range(6)
    ]
    with pytest.raises(InputError, match="Stratum"):
        group_kfold_cases(small_stratum, n_splits=2, stratify=True)

    missing_lbl = [
        CaseRecord(case_id="m0", patient_id="mp0", label=None),
        CaseRecord(case_id="m1", patient_id="mp1", label=1),
    ]
    with pytest.raises(ContractViolationError, match="non-None labels"):
        group_kfold_cases(missing_lbl, n_splits=2, stratify=True)

    inconsistent = [
        CaseRecord(case_id="i0", patient_id="ip0", label=0),
        CaseRecord(case_id="i1", patient_id="ip0", label=1),
        CaseRecord(case_id="i2", patient_id="ip1", label=0),
    ]
    with pytest.raises(ContractViolationError, match="consistent label"):
        group_kfold_cases(inconsistent, n_splits=2, stratify=True)

    with pytest.raises(ContractViolationError, match="missing label"):
        group_kfold_cases(cohort[:4], n_splits=2, stratify=True, patient_stratify_labels={})


def test_leave_site_out_splits_and_leakage_rejections() -> None:
    cohort = _make_multisite_cohort()
    plan = leave_site_out_splits(cohort, min_test_cases=1)
    assert plan.strategy == "leave_site_out"
    assert plan.seed is None
    assert plan.stratified is False
    assert [fold.held_out_site for fold in plan.folds] == ["SiteA", "SiteB", "SiteC"]

    all_test: list[str] = []
    for fold in plan.folds:
        assert fold.train_patient_ids().isdisjoint(fold.test_patient_ids())
        assert all(rec.site_id == fold.held_out_site for rec in fold.test)
        assert all(rec.site_id != fold.held_out_site for rec in fold.train)
        all_test.extend(rec.case_id for rec in fold.test)
    assert set(all_test) == {rec.case_id for rec in cohort}

    decoded = json.loads(json.dumps(plan.to_dict(), allow_nan=False))
    assert decoded["folds"][0]["held_out_site"] == "SiteA"

    # min_test_cases filters out smaller sites cleanly and errors if none qualify.
    tiny = [
        CaseRecord(case_id="a1", patient_id="pa1", site_id="A"),
        CaseRecord(case_id="b1", patient_id="pb1", site_id="B"),
        CaseRecord(case_id="b2", patient_id="pb2", site_id="B"),
    ]
    filtered = leave_site_out_splits(tiny, min_test_cases=2)
    assert [f.held_out_site for f in filtered.folds] == ["B"]
    with pytest.raises(InputError, match="min_test_cases"):
        leave_site_out_splits(tiny, min_test_cases=10)

    # Missing site_id raises MissingMetadataError (subclass of InputError).
    with pytest.raises(MissingMetadataError, match="site_id"):
        leave_site_out_splits([CaseRecord(case_id="n1", patient_id="pn1", site_id=None)])

    # Same patient appearing at two sites is strictly rejected.
    leaked = [
        CaseRecord(case_id="l1", patient_id="shared_p", site_id="SiteA"),
        CaseRecord(case_id="l2", patient_id="shared_p", site_id="SiteB"),
        CaseRecord(case_id="l3", patient_id="other_p", site_id="SiteB"),
    ]
    with pytest.raises(ContractViolationError, match="multiple sites"):
        leave_site_out_splits(leaked)

    # Fewer than 2 sites rejected.
    with pytest.raises(InputError, match=">= 2 distinct sites"):
        leave_site_out_splits(
            [
                CaseRecord(case_id="s1", patient_id="p1", site_id="Only"),
                CaseRecord(case_id="s2", patient_id="p2", site_id="Only"),
            ]
        )

    # Empty records and invalid min_test_cases / duplicates rejected.
    with pytest.raises(InputError, match="empty"):
        leave_site_out_splits([])
    with pytest.raises(ContractViolationError, match="min_test_cases"):
        leave_site_out_splits(cohort, min_test_cases=0)
    with pytest.raises(ContractViolationError, match="Duplicate case_id"):
        leave_site_out_splits([cohort[0], cohort[0]])

    # Direct CrossValidationFold / CrossValidationPlan invariant guards.
    r1 = CaseRecord(case_id="x1", patient_id="px1", site_id="A")
    r2 = CaseRecord(case_id="x2", patient_id="px1", site_id="A")
    with pytest.raises(ContractViolationError, match="Patient leakage"):
        CrossValidationFold(fold_id="bad", train=(r1,), test=(r2,))
    with pytest.raises(ContractViolationError, match="non-empty"):
        CrossValidationFold(fold_id="bad", train=(r1,), test=())
    with pytest.raises(ContractViolationError, match="at least one fold"):
        CrossValidationPlan(strategy="custom", folds=())
