# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
from typing import Literal

import pytest

import pynumbra
from pynumbra.core import (
    NestedSplitFold as CoreNestedSplitFold,
)
from pynumbra.core import (
    NestedSplitPlan as CoreNestedSplitPlan,
)
from pynumbra.core import (
    nested_splits as core_nested_splits,
)
from pynumbra.core.splits import (
    CaseRecord,
    CrossValidationFold,
    CrossValidationPlan,
    NestedSplitFold,
    NestedSplitPlan,
    SplitAssignment,
    group_kfold_cases,
    group_split_cases,
    leave_site_out_splits,
    nested_splits,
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


def test_nested_splits_reexports_lso_and_permutation_invariance() -> None:
    assert pynumbra.NestedSplitFold is NestedSplitFold
    assert pynumbra.NestedSplitPlan is NestedSplitPlan
    assert pynumbra.nested_splits is nested_splits
    assert CoreNestedSplitFold is NestedSplitFold
    assert CoreNestedSplitPlan is NestedSplitPlan
    assert core_nested_splits is nested_splits

    cohort = _make_multisite_cohort()
    plan_a = nested_splits(
        cohort,
        outer_strategy="leave_site_out",
        n_inner_splits=3,
        stratify=True,
        seed=17,
    )
    plan_b = nested_splits(
        list(reversed(cohort)),
        outer_strategy="leave_site_out",
        n_inner_splits=3,
        stratify=True,
        seed=17,
    )
    rng = __import__("random").Random(1234)
    shuffled = list(cohort)
    rng.shuffle(shuffled)
    plan_c = nested_splits(
        shuffled,
        outer_strategy="leave_site_out",
        n_inner_splits=3,
        stratify=True,
        seed=17,
    )
    plan_diff = nested_splits(
        cohort,
        outer_strategy="leave_site_out",
        n_inner_splits=3,
        stratify=True,
        seed=99,
    )

    assert isinstance(plan_a, NestedSplitPlan)
    assert plan_a.outer_strategy == "leave_site_out"
    assert plan_a.inner_strategy == "group_kfold"
    assert plan_a.n_outer_splits is None
    assert plan_a.n_inner_splits == 3
    assert plan_a.stratified is True
    assert plan_a.digest() == plan_b.digest() == plan_c.digest()
    assert plan_a.digest() != plan_diff.digest()
    assert [f.held_out_site for f in plan_a.folds] == ["SiteA", "SiteB", "SiteC"]

    all_patient_ids = {rec.patient_id for rec in cohort}
    outer_test_cases: list[str] = []
    for fold in plan_a.folds:
        assert isinstance(fold, NestedSplitFold)
        p_tr = fold.outer_train_patient_ids()
        p_te = fold.outer_test_patient_ids()
        assert p_tr.isdisjoint(p_te)
        assert all(rec.site_id == fold.held_out_site for rec in fold.outer_test)
        assert all(rec.site_id != fold.held_out_site for rec in fold.outer_train)
        outer_train_case_ids = {rec.case_id for rec in fold.outer_train}
        assert len(fold.inner_plan.folds) == 3
        inner_test_union: set[str] = set()
        for inner_fold in fold.inner_plan.folds:
            inner_all_cases = {rec.case_id for rec in (*inner_fold.train, *inner_fold.test)}
            assert inner_all_cases == outer_train_case_ids
            inner_all_pats = inner_fold.train_patient_ids() | inner_fold.test_patient_ids()
            assert inner_all_pats.isdisjoint(p_te)
            assert inner_fold.train_patient_ids().isdisjoint(inner_fold.test_patient_ids())
            inner_test_union.update(rec.case_id for rec in inner_fold.test)
        assert inner_test_union == outer_train_case_ids
        outer_test_cases.extend(rec.case_id for rec in fold.outer_test)
    assert set(outer_test_cases) == {rec.case_id for rec in cohort}

    # Verify strict RFC-8259 JSON serialization and zero raw patient_id strings.
    serialized = json.dumps(plan_a.to_dict(), allow_nan=False)
    decoded = json.loads(serialized)
    assert decoded["n_outer_splits"] is None
    assert decoded["n_inner_splits"] == 3
    assert decoded["folds"][0]["n_outer_train_patients"] == len(
        plan_a.folds[0].outer_train_patient_ids()
    )
    assert decoded["folds"][0]["n_outer_test_patients"] == len(
        plan_a.folds[0].outer_test_patient_ids()
    )
    for pid in all_patient_ids:
        assert pid not in serialized


def test_nested_splits_group_kfold_and_patient_stratify_labels() -> None:
    cohort = _make_multisite_cohort()
    pat_labels = {
        rec.patient_id: ("grp_a" if int(rec.patient_id.split("_")[1]) < 15 else "grp_b")
        for rec in cohort
    }
    plan = nested_splits(
        cohort,
        outer_strategy="group_kfold",
        n_outer_splits=3,
        n_inner_splits=2,
        stratify=True,
        patient_stratify_labels=pat_labels,
        seed=5,
    )
    assert plan.outer_strategy == "group_kfold"
    assert plan.n_outer_splits == 3
    assert plan.n_inner_splits == 2
    assert len(plan.folds) == 3
    for fold in plan.folds:
        assert fold.held_out_site is None
        assert fold.outer_train_patient_ids().isdisjoint(fold.outer_test_patient_ids())
        assert len(fold.inner_plan.folds) == 2

    # Unstratified group_kfold ignores unused patient_stratify_labels=None cleanly.
    plan_rev = nested_splits(
        list(reversed(cohort)),
        outer_strategy="group_kfold",
        n_outer_splits=3,
        n_inner_splits=2,
        stratify=False,
        seed=5,
    )
    plan_fwd = nested_splits(
        cohort,
        outer_strategy="group_kfold",
        n_outer_splits=3,
        n_inner_splits=2,
        stratify=False,
        seed=5,
    )
    assert plan_rev.digest() == plan_fwd.digest()


def test_nested_splits_and_dataclasses_reject_invalid_and_leaked_inputs() -> None:
    cohort = _make_multisite_cohort()

    # Parameter validation on nested_splits.
    with pytest.raises(ContractViolationError, match="outer_strategy"):
        nested_splits(cohort, outer_strategy="invalid")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="n_inner_splits"):
        nested_splits(cohort, n_inner_splits=1)
    with pytest.raises(ContractViolationError, match="n_inner_splits"):
        nested_splits(cohort, n_inner_splits=True)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="n_outer_splits"):
        nested_splits(cohort, outer_strategy="group_kfold", n_outer_splits=1)
    with pytest.raises(ContractViolationError, match="n_outer_splits"):
        nested_splits(cohort, outer_strategy="group_kfold", n_outer_splits=False)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="seed"):
        nested_splits(cohort, seed=True)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="stratify"):
        nested_splits(cohort, stratify="yes")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError, match="patient_stratify_labels"):
        nested_splits(cohort, stratify=False, patient_stratify_labels={"mp_000": 1})
    with pytest.raises(InputError, match="empty"):
        nested_splits([])
    with pytest.raises(ContractViolationError, match="Duplicate case_id"):
        nested_splits([cohort[0], cohort[0]])
    with pytest.raises(MissingMetadataError, match="site_id"):
        nested_splits(
            [CaseRecord(case_id="n1", patient_id="pn1", site_id=None)],
            outer_strategy="leave_site_out",
            n_inner_splits=2,
        )
    leaked_lso = [
        CaseRecord(case_id="l1", patient_id="shared", site_id="A"),
        CaseRecord(case_id="l2", patient_id="shared", site_id="B"),
        CaseRecord(case_id="l3", patient_id="p2", site_id="A"),
        CaseRecord(case_id="l4", patient_id="p3", site_id="B"),
    ]
    with pytest.raises(ContractViolationError, match="multiple sites"):
        nested_splits(leaked_lso, outer_strategy="leave_site_out", n_inner_splits=2)

    # Insufficient unique patients in outer_train for n_inner_splits.
    tiny = [
        CaseRecord(case_id="c1", patient_id="p1", label=0, site_id="A"),
        CaseRecord(case_id="c2", patient_id="p2", label=1, site_id="A"),
        CaseRecord(case_id="c3", patient_id="p3", label=0, site_id="B"),
    ]
    with pytest.raises(InputError, match="unique patients"):
        nested_splits(tiny, outer_strategy="leave_site_out", n_inner_splits=3)

    # Missing key in patient_stratify_labels.
    with pytest.raises(ContractViolationError, match="missing label"):
        nested_splits(
            cohort,
            outer_strategy="leave_site_out",
            n_inner_splits=2,
            stratify=True,
            patient_stratify_labels={},
        )

    # Insufficient per-stratum patients inside an outer_train fold.
    skewed_stratum = [
        CaseRecord(case_id="s0", patient_id="sp0", label=0, site_id="A"),
        CaseRecord(case_id="s1", patient_id="sp1", label=0, site_id="A"),
        CaseRecord(case_id="s2", patient_id="sp2", label=1, site_id="A"),
        CaseRecord(case_id="s3", patient_id="sp3", label=1, site_id="A"),
        CaseRecord(case_id="s4", patient_id="sp4", label=0, site_id="B"),
        CaseRecord(case_id="s5", patient_id="sp5", label=1, site_id="B"),
        CaseRecord(case_id="s6", patient_id="sp6", label=1, site_id="B"),
    ]
    with pytest.raises(InputError, match="Stratum"):
        nested_splits(
            skewed_stratum,
            outer_strategy="leave_site_out",
            n_inner_splits=2,
            stratify=True,
        )

    # Direct NestedSplitFold / NestedSplitPlan invariant checks.
    r1 = CaseRecord(case_id="x1", patient_id="px1", site_id="A")
    r2 = CaseRecord(case_id="x2", patient_id="px2", site_id="A")
    r3 = CaseRecord(case_id="x3", patient_id="px3", site_id="B")
    r4 = CaseRecord(case_id="x4", patient_id="px4", site_id="B")
    valid_inner = group_kfold_cases((r1, r2), n_splits=2, seed=0)

    good_fold = NestedSplitFold(
        fold_id="site_B",
        outer_train=(r1, r2),
        outer_test=(r3,),
        inner_plan=valid_inner,
        held_out_site="B",
    )
    assert good_fold.outer_train_patient_ids() == frozenset({"px1", "px2"})

    with pytest.raises(ContractViolationError, match="fold_id"):
        NestedSplitFold(fold_id=" ", outer_train=(r1, r2), outer_test=(r3,), inner_plan=valid_inner)
    with pytest.raises(ContractViolationError, match="inner_plan"):
        NestedSplitFold(
            fold_id="f0",
            outer_train=(r1, r2),
            outer_test=(r3,),
            inner_plan="bad",  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="non-empty"):
        NestedSplitFold(fold_id="f0", outer_train=(), outer_test=(r3,), inner_plan=valid_inner)
    with pytest.raises(ContractViolationError, match="Duplicate case_id"):
        NestedSplitFold(
            fold_id="f0", outer_train=(r1, r2), outer_test=(r1,), inner_plan=valid_inner
        )
    r3_leak = CaseRecord(case_id="x3", patient_id="px1", site_id="B")
    with pytest.raises(ContractViolationError, match="Outer patient leakage"):
        NestedSplitFold(
            fold_id="f0", outer_train=(r1, r2), outer_test=(r3_leak,), inner_plan=valid_inner
        )
    # Dropped case in inner plan.
    bad_inner_drop = CrossValidationPlan(
        strategy="group_kfold",
        folds=(CrossValidationFold(fold_id="i0", train=(r1,), test=(r2,)),),
    )
    with pytest.raises(ContractViolationError, match="does not exactly match"):
        NestedSplitFold(
            fold_id="f0", outer_train=(r1, r2, r4), outer_test=(r3,), inner_plan=bad_inner_drop
        )
    # Inner fold contains same case_id as outer_train but mutated patient_id matching outer_test.
    r2_mut = CaseRecord(case_id="x2", patient_id="px3", site_id="A")
    mut_inner = CrossValidationPlan(
        strategy="group_kfold",
        folds=(CrossValidationFold(fold_id="i0", train=(r1,), test=(r2_mut,)),),
    )
    with pytest.raises(ContractViolationError, match="leaks outer_test"):
        NestedSplitFold(fold_id="f0", outer_train=(r1, r2), outer_test=(r3,), inner_plan=mut_inner)

    # NestedSplitPlan validations.
    with pytest.raises(ContractViolationError, match="outer_strategy"):
        NestedSplitPlan(
            outer_strategy="bad",  # type: ignore[arg-type]
            folds=(good_fold,),
            n_inner_splits=2,
        )
    with pytest.raises(ContractViolationError, match="inner_strategy"):
        NestedSplitPlan(
            outer_strategy="leave_site_out",
            folds=(good_fold,),
            n_inner_splits=2,
            inner_strategy="",
        )
    with pytest.raises(ContractViolationError, match="n_inner_splits"):
        NestedSplitPlan(
            outer_strategy="leave_site_out",
            folds=(good_fold,),
            n_inner_splits=1,
        )
    with pytest.raises(ContractViolationError, match="must be an integer >= 2"):
        NestedSplitPlan(
            outer_strategy="group_kfold",
            folds=(good_fold,),
            n_inner_splits=2,
            n_outer_splits=None,
        )
    with pytest.raises(ContractViolationError, match="must be None"):
        NestedSplitPlan(
            outer_strategy="leave_site_out",
            folds=(good_fold,),
            n_inner_splits=2,
            n_outer_splits=2,
        )
    with pytest.raises(ContractViolationError, match="seed"):
        NestedSplitPlan(
            outer_strategy="leave_site_out",
            folds=(good_fold,),
            n_inner_splits=2,
            seed=True,
        )
    with pytest.raises(ContractViolationError, match="stratified"):
        NestedSplitPlan(
            outer_strategy="leave_site_out",
            folds=(good_fold,),
            n_inner_splits=2,
            stratified=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ContractViolationError, match="at least one fold"):
        NestedSplitPlan(outer_strategy="leave_site_out", folds=(), n_inner_splits=2)
    with pytest.raises(ContractViolationError, match="NestedSplitFold instances"):
        NestedSplitPlan(
            outer_strategy="leave_site_out",
            folds=("bad",),  # type: ignore[arg-type]
            n_inner_splits=2,
        )
    # CA-004 regressions: fold counts must match n_inner_splits and n_outer_splits.
    with pytest.raises(ContractViolationError, match="n_inner_splits=3"):
        NestedSplitPlan(
            outer_strategy="leave_site_out",
            folds=(good_fold,),  # inner_plan has 2 folds, not 3
            n_inner_splits=3,
        )
    with pytest.raises(ContractViolationError, match="n_outer_splits=2"):
        NestedSplitPlan(
            outer_strategy="group_kfold",
            folds=(good_fold,),  # only 1 outer fold, not 2
            n_inner_splits=2,
            n_outer_splits=2,
        )
