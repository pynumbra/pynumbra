# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
from dataclasses import FrozenInstanceError
from typing import Any, cast

import numpy as np
import pytest

import pynumbra
import pynumbra.core as core
from pynumbra import (
    CohortAuditResult,
    CohortRow,
    CovariateShiftSummary,
    CovariateSiteStats,
    LabelDiscordanceSummary,
    PatientCluster,
    audit_cohort_integrity,
)
from pynumbra.errors import InputError


def _json_payload(result: CohortAuditResult) -> dict[str, Any]:
    payload = result.to_dict()
    encoded = json.dumps(payload, allow_nan=False)
    assert json.loads(encoded) == payload
    assert isinstance(payload, dict)
    return payload


def _codes(result: CohortAuditResult) -> list[str]:
    return [finding.code for finding in result.findings]


def test_public_exports_and_empty_cohort_edge_case() -> None:
    for name in (
        "CohortAuditResult",
        "CohortRow",
        "CovariateShiftSummary",
        "CovariateSiteStats",
        "LabelDiscordanceSummary",
        "PatientCluster",
        "audit_cohort_integrity",
    ):
        assert getattr(pynumbra, name) is getattr(core, name)

    result = audit_cohort_integrity([])
    assert isinstance(result, CohortAuditResult)
    assert result.n_rows == 0
    assert result.n_unique_cases == 0
    assert result.n_unique_patients == 0
    assert result.sites == ()
    assert result.duplicate_case_ids == ()
    assert result.repeat_patient_clusters == ()
    assert result.cross_site_patient_ids == ()
    assert result.placeholder_patient_id_counts == {}
    assert result.placeholder_row_count == 0
    assert result.patient_id_collapse_flagged is False
    assert result.max_cases_per_patient == 0
    assert result.max_patient_case_share == 0.0
    assert result.metadata_columns == ()
    assert result.overall_missingness == {"label": 0.0}
    assert result.site_missingness == {}
    assert result.missingness_gap_by_field == {"label": 0.0}
    assert result.max_missingness_gap == 0.0
    assert result.label_discordance == {}
    assert result.site_class_counts == {}
    assert result.site_label_prevalence == {}
    assert result.max_prevalence_spread == 0.0
    assert result.prevalence_shift_flagged is False
    assert result.numeric_covariate_shift == {}
    assert result.findings == ()

    payload = _json_payload(result)
    assert payload["findings"] == []
    markdown = result.to_markdown()
    assert markdown == result.to_markdown()
    assert markdown.startswith("# Cohort Integrity Audit\n")
    assert "- No findings." in markdown
    with pytest.raises(FrozenInstanceError):
        cast(Any, result).n_rows = 5


def test_clean_multi_site_cohort_exact_metrics_and_markdown() -> None:
    rows = [
        CohortRow(
            "C1",
            "P1",
            site_id="S1",
            timepoint="baseline",
            label="A",
            secondary_labels={"review": "A"},
            metadata={"age": 10, "note": "alpha", "empty": None},
        ),
        CohortRow(
            "C2",
            "P2",
            site_id="S1",
            timepoint="followup",
            label="B",
            secondary_labels={"review": "B"},
            metadata={"age": 20, "note": "beta", "empty": None},
        ),
        CohortRow(
            "C3",
            "P3",
            site_id="S2",
            timepoint=0,
            label="A",
            secondary_labels={"review": "A"},
            metadata={"age": 10, "note": "gamma", "empty": None},
        ),
        CohortRow(
            "C4",
            "P4",
            site_id="S2",
            timepoint=1,
            label="B",
            secondary_labels={"review": "B"},
            metadata={"age": 20, "note": "delta", "empty": None},
        ),
    ]
    result = audit_cohort_integrity(rows)
    assert result.findings == ()
    assert result.n_rows == 4
    assert result.n_unique_cases == 4
    assert result.n_unique_patients == 4
    assert result.sites == ("S1", "S2")
    assert result.metadata_columns == ("age", "empty", "note")
    assert result.max_cases_per_patient == 1
    assert result.max_patient_case_share == 0.25
    assert result.patient_id_collapse_flagged is False

    assert result.overall_missingness == {
        "label": 0.0,
        "age": 0.0,
        "empty": 1.0,
        "note": 0.0,
    }
    assert result.site_missingness == {
        "S1": {"label": 0.0, "age": 0.0, "empty": 1.0, "note": 0.0},
        "S2": {"label": 0.0, "age": 0.0, "empty": 1.0, "note": 0.0},
    }
    assert result.missingness_gap_by_field == {
        "label": 0.0,
        "age": 0.0,
        "empty": 0.0,
        "note": 0.0,
    }
    assert result.max_missingness_gap == 0.0

    review = result.label_discordance["review"]
    assert review.secondary_label == "review"
    assert review.n_compared == 4
    assert review.discordant_count == 0
    assert review.agreement_rate == 1.0
    assert review.discordance_rate == 0.0
    assert review.cohen_kappa == pytest.approx(1.0)
    assert review.confusion == {"A": {"A": 2}, "B": {"B": 2}}
    assert review.per_site_compared == {"S1": 2, "S2": 2}
    assert review.per_site_discordance == {"S1": 0, "S2": 0}
    assert review.per_site_discordance_rate == {"S1": 0.0, "S2": 0.0}

    assert result.site_class_counts == {
        "S1": {"A": 1, "B": 1},
        "S2": {"A": 1, "B": 1},
    }
    assert result.site_label_prevalence == {
        "S1": {"A": 0.5, "B": 0.5},
        "S2": {"A": 0.5, "B": 0.5},
    }
    assert result.max_prevalence_spread == 0.0
    assert result.prevalence_shift_flagged is False

    age = result.numeric_covariate_shift["age"]
    assert isinstance(age, CovariateShiftSummary)
    assert "empty" not in result.numeric_covariate_shift
    assert "note" not in result.numeric_covariate_shift
    s1_stats = age.site_stats["S1"]
    s2_stats = age.site_stats["S2"]
    assert s1_stats.n_finite == 2
    assert s1_stats.median == 15.0
    assert s1_stats.iqr == 5.0
    assert s1_stats.mean == 15.0
    assert s1_stats.std == pytest.approx(5.0)
    assert isinstance(s2_stats, CovariateSiteStats)
    assert s2_stats.n_finite == 2
    assert s2_stats.median == 15.0
    assert s2_stats.iqr == 5.0
    assert s2_stats.mean == 15.0
    assert s2_stats.std == pytest.approx(5.0)
    assert age.pairwise_smd == {"S1|S2": 0.0}
    assert age.max_abs_smd == 0.0
    assert age.max_smd_site_pair == ("S1", "S2")

    payload = _json_payload(result)
    assert payload["label_discordance"]["review"]["cohen_kappa"] == pytest.approx(1.0)
    assert payload["numeric_covariate_shift"]["age"]["max_abs_smd"] == 0.0
    markdown = result.to_markdown()
    assert markdown == result.to_markdown()
    assert "| Rows | 4 |" in markdown
    assert "| S1 | label | 0.000 |" in markdown
    assert "| review | 4 | 0 | 1.000 | 1.000 |" in markdown
    assert "| S1 | A | 1 | 0.500 |" in markdown
    assert "### Pairwise Standardized Mean Differences" in markdown
    assert "- No findings." in markdown


def test_duplicate_cases_repeat_patients_longitudinal_and_cross_site_collision() -> None:
    rows = [
        CohortRow("C1", "P1", site_id="S1", timepoint="t0"),
        CohortRow("C1", "P1", site_id="S1", timepoint="t1"),
        CohortRow("C2", "P2", site_id="S1", timepoint="t0"),
        CohortRow("C3", "P2", site_id="S2", timepoint=1.0),
        CohortRow("C4", "P2", site_id="S2", timepoint=float("nan")),
        CohortRow("C6", "P2", site_id="S2", timepoint=float("inf")),
        CohortRow("C7", "P2", site_id="S2", timepoint=2),
    ]
    result = audit_cohort_integrity(
        rows,
        max_cases_per_patient_warning=5,
        max_patient_share_warning=0.9,
    )
    assert result.duplicate_case_ids == ("C1",)
    assert dict(result.duplicate_case_counts) == {"C1": 2}
    assert result.cross_site_patient_ids == ("P2",)
    assert result.repeat_patient_clusters
    assert len(result.repeat_patient_clusters) == 2
    first_cluster, second_cluster = result.repeat_patient_clusters
    assert isinstance(first_cluster, PatientCluster)
    assert first_cluster.patient_id == "P1"
    assert first_cluster.case_ids == ("C1", "C1")
    assert first_cluster.site_ids == ("S1",)
    assert first_cluster.case_count == 2
    assert dict(first_cluster.timepoint_counts) == {"t0": 1, "t1": 1}
    assert first_cluster.distinct_timepoint_count == 2
    assert first_cluster.missing_timepoint_count == 0
    assert first_cluster.cross_site is False

    assert second_cluster.patient_id == "P2"
    assert second_cluster.case_ids == ("C2", "C3", "C4", "C6", "C7")
    assert second_cluster.site_ids == ("S1", "S2")
    assert second_cluster.case_count == 5
    assert dict(second_cluster.timepoint_counts) == {"1": 1, "2": 1, "inf": 1, "t0": 1}
    assert second_cluster.distinct_timepoint_count == 4
    assert second_cluster.missing_timepoint_count == 1
    assert second_cluster.cross_site is True

    assert result.max_cases_per_patient == 5
    assert result.max_patient_case_share == pytest.approx(5 / 7)
    assert result.patient_id_collapse_flagged is False
    assert result.placeholder_row_count == 0
    assert _codes(result) == ["duplicate_case_ids", "cross_site_patient_collision"]
    duplicate_finding = result.findings[0]
    collision_finding = result.findings[1]
    assert duplicate_finding.severity in {"error", "critical"}
    assert collision_finding.severity in {"error", "critical"}
    assert "C1" not in duplicate_finding.message
    assert "P2" not in collision_finding.message
    payload = _json_payload(result)
    assert payload["repeat_patient_clusters"][1]["case_count"] == 5
    markdown = result.to_markdown()
    assert "**[" + duplicate_finding.severity + "]" in markdown
    assert "`cross_site_patient_collision`" in markdown


def test_placeholder_ids_patient_collapse_and_unspecified_sites() -> None:
    rows = [
        {"case_id": "C1", "patient_id": "unknown", "site_id": "S1", "label": "A"},
        {"case_id": "C2", "patient_id": " N/A ", "site_id": "S1", "label": "A"},
        {"case_id": "C3", "patient_id": "TBD", "site_id": "S1", "label": "B"},
        {"case_id": "C4", "patient_id": "0", "site_id": "S2", "label": "B"},
        {"case_id": "C5", "patient_id": "P1", "site_id": "S1", "label": "A"},
        {"case_id": "C6", "patient_id": "P1", "site_id": "S1", "label": "B"},
        {"case_id": "C7", "patient_id": "P1", "site_id": "S1", "label": "A"},
    ]
    result = audit_cohort_integrity(
        rows,
        placeholder_ids="TBD",
        max_cases_per_patient_warning=2,
        max_prevalence_spread=1.0,
    )
    assert dict(result.placeholder_patient_id_counts) == {
        "0": 1,
        "n/a": 1,
        "tbd": 1,
        "unknown": 1,
    }
    assert result.placeholder_row_count == 4
    assert result.max_cases_per_patient == 3
    assert result.max_patient_case_share == pytest.approx(3 / 7)
    assert result.patient_id_collapse_flagged is True
    assert _codes(result) == ["placeholder_patient_ids", "patient_id_collapse"]
    collapse_finding = result.findings[1]
    assert collapse_finding.severity == "warning"
    assert "P1" not in collapse_finding.message
    _json_payload(result)

    list_result = audit_cohort_integrity(
        [{"case_id": "C1", "patient_id": "Custom"}],
        placeholder_ids=[" custom "],
        max_patient_share_warning=1.0,
    )
    assert dict(list_result.placeholder_patient_id_counts) == {"custom": 1}
    assert list_result.sites == ("__unspecified__",)

    share_only = audit_cohort_integrity(
        [
            {"case_id": "C1", "patient_id": "P1", "site_id": "S1"},
            {"case_id": "C2", "patient_id": "P1", "site_id": "S1"},
            {"case_id": "C3", "patient_id": "P1", "site_id": "S1"},
            {"case_id": "C4", "patient_id": "P2", "site_id": "S1"},
        ],
        max_cases_per_patient_warning=10,
        max_patient_share_warning=0.5,
    )
    assert share_only.max_cases_per_patient == 3
    assert share_only.patient_id_collapse_flagged is True
    assert _codes(share_only) == ["patient_id_collapse"]
    cluster = share_only.repeat_patient_clusters[0]
    assert cluster.timepoint_counts == {}
    assert cluster.distinct_timepoint_count == 0
    assert cluster.missing_timepoint_count == 3

    minimal = audit_cohort_integrity(
        [
            {"case_id": "C1", "patient_id": "P1"},
            {"case_id": "C2", "patient_id": "P2", "site_id": "   "},
        ]
    )
    assert minimal.sites == ("__unspecified__",)
    assert minimal.n_rows == 2
    assert minimal.n_unique_patients == 2
    assert minimal.findings == ()


def test_site_stratified_missingness_rates_and_thresholds() -> None:
    rows = [
        CohortRow(
            "C1",
            "P1",
            site_id="S1",
            label="A",
            metadata={"age": 10.0, "note": "ok", "flag": float("nan")},
        ),
        CohortRow(
            "C2",
            "P2",
            site_id="S1",
            label=None,
            metadata={"age": "", "note": "   "},
        ),
        CohortRow(
            "C3",
            "P3",
            site_id="S2",
            label="B",
            metadata={"age": 20.0, "note": "text", "flag": None},
        ),
        CohortRow(
            "C4",
            "P4",
            site_id="S2",
            label="B",
            metadata={"age": 30.0, "note": np.nan, "flag": "yes"},
        ),
        CohortRow(
            "C5",
            "P5",
            site_id="S2",
            label="A",
            metadata={"age": 40.0, "note": "more", "flag": ""},
        ),
    ]
    result = audit_cohort_integrity(rows, max_prevalence_spread=1.0, max_smd_warning=1e9)
    assert result.metadata_columns == ("age", "flag", "note")
    assert result.overall_missingness["label"] == pytest.approx(0.2)
    assert result.overall_missingness["age"] == pytest.approx(0.2)
    assert result.overall_missingness["note"] == pytest.approx(0.4)
    assert result.overall_missingness["flag"] == pytest.approx(0.8)
    assert result.site_missingness["S1"]["label"] == pytest.approx(0.5)
    assert result.site_missingness["S1"]["flag"] == pytest.approx(1.0)
    assert result.site_missingness["S2"]["label"] == 0.0
    assert result.site_missingness["S2"]["note"] == pytest.approx(1 / 3)
    assert result.site_missingness["S2"]["flag"] == pytest.approx(2 / 3)
    assert result.missingness_gap_by_field["label"] == pytest.approx(0.5)
    assert result.missingness_gap_by_field["note"] == pytest.approx(0.5 - 1 / 3)
    assert result.missingness_gap_by_field["flag"] == pytest.approx(1 / 3)
    assert result.max_missingness_gap == pytest.approx(0.5)
    assert _codes(result) == ["site_missingness_disparity"] * 4
    assert all(f.severity == "warning" for f in result.findings)
    assert result.numeric_covariate_shift["age"].max_abs_smd is not None
    payload = _json_payload(result)
    assert payload["site_missingness"]["S1"]["flag"] == 1.0

    relaxed = audit_cohort_integrity(
        rows,
        max_missingness_gap=0.5,
        max_prevalence_spread=1.0,
        max_smd_warning=1e9,
    )
    assert relaxed.max_missingness_gap == pytest.approx(0.5)
    assert relaxed.findings == ()


def test_label_discordance_exact_kappa_confusion_and_degenerate_cases() -> None:
    rows = [
        CohortRow(
            "C1",
            "P1",
            site_id="S1",
            label="0",
            secondary_labels={"srcA": "0", "srcB": "0", "srcC": "0", "srcEmpty": None},
        ),
        CohortRow(
            "C2",
            "P2",
            site_id="S1",
            label="0",
            secondary_labels={"srcA": "1", "srcB": "0", "srcC": "", "srcEmpty": np.nan},
        ),
        CohortRow(
            "C3",
            "P3",
            site_id="S2",
            label="1",
            secondary_labels={"srcA": "1", "srcB": "1"},
        ),
        CohortRow(
            "C4",
            "P4",
            site_id="S2",
            label="1",
            secondary_labels={"srcA": "1", "srcB": "1", "srcC": None, "srcEmpty": "   "},
        ),
    ]
    result = audit_cohort_integrity(rows, max_label_discordance=0.2, max_prevalence_spread=1.0)
    assert list(result.label_discordance) == ["srcA", "srcB", "srcC", "srcEmpty"]
    src_a = result.label_discordance["srcA"]
    assert isinstance(src_a, LabelDiscordanceSummary)
    assert src_a.n_compared == 4
    assert src_a.discordant_count == 1
    assert src_a.agreement_rate == pytest.approx(0.75)
    assert src_a.discordance_rate == pytest.approx(0.25)
    assert src_a.cohen_kappa == pytest.approx(0.5)
    assert src_a.confusion == {"0": {"0": 1, "1": 1}, "1": {"1": 2}}
    assert dict(src_a.per_site_compared) == {"S1": 2, "S2": 2}
    assert dict(src_a.per_site_discordance) == {"S1": 1, "S2": 0}
    assert dict(src_a.per_site_discordance_rate) == {"S1": 0.5, "S2": 0.0}

    src_b = result.label_discordance["srcB"]
    assert src_b.discordant_count == 0
    assert src_b.cohen_kappa == pytest.approx(1.0)
    assert src_b.confusion == {"0": {"0": 2}, "1": {"1": 2}}

    src_c = result.label_discordance["srcC"]
    assert src_c.n_compared == 1
    assert src_c.agreement_rate == 1.0
    assert src_c.cohen_kappa is None
    assert src_c.confusion == {"0": {"0": 1}}

    src_empty = result.label_discordance["srcEmpty"]
    assert src_empty.n_compared == 0
    assert src_empty.agreement_rate is None
    assert src_empty.discordance_rate is None
    assert src_empty.cohen_kappa is None
    assert src_empty.confusion == {}
    assert dict(src_empty.per_site_compared) == {}
    assert dict(src_empty.per_site_discordance_rate) == {}

    assert _codes(result) == ["label_discordance"]
    assert result.findings[0].severity == "warning"
    assert "srcA" in result.findings[0].message
    payload = _json_payload(result)
    assert payload["label_discordance"]["srcA"]["cohen_kappa"] == pytest.approx(0.5)
    assert payload["label_discordance"]["srcEmpty"]["agreement_rate"] is None
    markdown = result.to_markdown()
    assert "| srcA | 4 | 1 | 0.750 | 0.500 |" in markdown
    assert "| srcC | 1 | 0 | 1.000 | n/a |" in markdown
    assert "| srcA | S1 | 2 | 1 | 0.500 |" in markdown

    single_class = audit_cohort_integrity(
        [
            CohortRow("C1", "P1", site_id="S1", label="A", secondary_labels={"review": "A"}),
            CohortRow("C2", "P2", site_id="S1", label="A", secondary_labels={"review": "A"}),
        ]
    )
    review = single_class.label_discordance["review"]
    assert review.agreement_rate == 1.0
    assert review.cohen_kappa is None
    assert single_class.findings == ()

    typed = audit_cohort_integrity(
        [
            {
                "case_id": "C1",
                "patient_id": "P1",
                "site_id": "S1",
                "label": 1,
                "secondary_labels": {"x": 1.0},
            },
            {
                "case_id": "C2",
                "patient_id": "P2",
                "site_id": "S1",
                "label": True,
                "secondary_labels": {"x": True},
            },
            {
                "case_id": "C3",
                "patient_id": "P3",
                "site_id": "S1",
                "label": ("a", 1),
                "secondary_labels": {"x": ("a", 1)},
            },
            {
                "case_id": "C4",
                "patient_id": "P4",
                "site_id": "S1",
                "label": 0.5,
                "secondary_labels": {"x": 0.5},
            },
            {
                "case_id": "C5",
                "patient_id": "P5",
                "site_id": "S1",
                "label": False,
                "secondary_labels": {"x": False},
            },
            {
                "case_id": "C6",
                "patient_id": "P6",
                "site_id": "S1",
                "label": float("inf"),
                "secondary_labels": {"x": float("inf")},
            },
            {
                "case_id": "C7",
                "patient_id": "P7",
                "site_id": "S1",
                "label": float("-inf"),
                "secondary_labels": {"x": float("-inf")},
            },
        ]
    )
    typed_summary = typed.label_discordance["x"]
    assert typed_summary.discordant_count == 0
    assert typed_summary.agreement_rate == 1.0
    assert typed_summary.cohen_kappa == pytest.approx(1.0)
    assert set(typed_summary.confusion) == {
        "1",
        "True",
        "('a', 1)",
        "0.5",
        "False",
        "inf",
        "-inf",
    }

    mismatched = audit_cohort_integrity(
        [
            CohortRow("C1", "P1", site_id="S1", label="a", secondary_labels={"x": 1}),
            CohortRow("C2", "P2", site_id="S1", label=True, secondary_labels={"x": 1}),
        ]
    )
    mismatch_summary = mismatched.label_discordance["x"]
    assert mismatch_summary.discordant_count == 2
    assert mismatch_summary.agreement_rate == 0.0
    assert mismatch_summary.cohen_kappa == pytest.approx(0.0)
    assert _codes(mismatched) == ["label_discordance"]


def test_label_identity_collision_consistency() -> None:
    probe = audit_cohort_integrity(
        [
            CohortRow("C1", "P1", site_id="S1", label=1, secondary_labels={"x": "1"}),
            CohortRow("C2", "P2", site_id="S1", label="1", secondary_labels={"x": 1}),
        ]
    )
    probe_summary = probe.label_discordance["x"]
    assert probe_summary.discordant_count == 2
    assert probe_summary.agreement_rate == 0.0
    assert probe_summary.confusion == {
        "number:1": {"str:1": 1},
        "str:1": {"number:1": 1},
    }
    assert probe_summary.cohen_kappa == pytest.approx(-1.0)
    assert _codes(probe) == ["label_discordance"]

    precision = audit_cohort_integrity(
        [
            CohortRow(
                "C1",
                "P1",
                site_id="S1",
                label=1.0000000000000002,
                secondary_labels={"x": 1.0000000000000002},
            ),
            CohortRow(
                "C2",
                "P2",
                site_id="S1",
                label=1.0000000000000004,
                secondary_labels={"x": 1.0000000000000004},
            ),
        ]
    )
    precision_summary = precision.label_discordance["x"]
    assert precision_summary.agreement_rate == 1.0
    assert precision_summary.discordant_count == 0
    assert precision_summary.cohen_kappa == pytest.approx(1.0)
    assert set(precision_summary.confusion) == {"number:1", "number:1#2"}
    assert all(row == {token: 1} for token, row in precision_summary.confusion.items())
    assert precision.findings == ()


def test_metadata_key_label_collision_is_audited() -> None:
    rows = [
        CohortRow(
            "C1",
            "P1",
            site_id="S1",
            label="A",
            metadata={"label": None, "metadata.label": "x"},
        ),
        CohortRow(
            "C2",
            "P2",
            site_id="S2",
            label="A",
            metadata={"label": "present", "metadata.label": None},
        ),
    ]
    result = audit_cohort_integrity(rows)
    assert result.metadata_columns == ("label", "metadata.label")
    assert result.overall_missingness["label"] == 0.0
    assert result.overall_missingness["metadata.label"] == 0.5
    assert result.overall_missingness["metadata.metadata.label"] == 0.5
    assert result.site_missingness["S1"]["metadata.label"] == 1.0
    assert result.site_missingness["S1"]["metadata.metadata.label"] == 0.0
    assert result.site_missingness["S2"]["metadata.label"] == 0.0
    assert result.site_missingness["S2"]["metadata.metadata.label"] == 1.0
    assert result.missingness_gap_by_field["label"] == 0.0
    assert result.missingness_gap_by_field["metadata.label"] == 1.0
    assert result.missingness_gap_by_field["metadata.metadata.label"] == 1.0
    assert _codes(result) == ["site_missingness_disparity"] * 2
    assert any("metadata.label" in f.message for f in result.findings)
    assert any("metadata.metadata.label" in f.message for f in result.findings)
    _json_payload(result)
    assert "| metadata.metadata.label |" in result.to_markdown()


def test_site_prevalence_shift_and_single_site_spread() -> None:
    rows = [
        CohortRow("C1", "P1", site_id="S1", label="A"),
        CohortRow("C2", "P2", site_id="S1", label="A"),
        CohortRow("C3", "P3", site_id="S1", label="B"),
        CohortRow("C4", "P4", site_id="S2", label="B"),
        CohortRow("C5", "P5", site_id="S2", label="B"),
        CohortRow("C6", "P6", site_id="S2", label="B"),
    ]
    result = audit_cohort_integrity(rows)
    assert dict(result.site_class_counts["S1"]) == {"A": 2, "B": 1}
    assert dict(result.site_class_counts["S2"]) == {"A": 0, "B": 3}
    assert result.site_label_prevalence["S1"]["A"] == pytest.approx(2 / 3)
    assert result.site_label_prevalence["S2"]["B"] == 1.0
    assert result.max_prevalence_spread == pytest.approx(2 / 3)
    assert result.prevalence_shift_flagged is True
    assert _codes(result) == ["site_prevalence_shift"]
    assert result.findings[0].severity == "warning"
    payload = _json_payload(result)
    assert payload["site_class_counts"]["S2"]["A"] == 0
    markdown = result.to_markdown()
    assert "`site_prevalence_shift`" in markdown

    mapping_rows: list[dict[str, Any]] = [
        {
            "case_id": "C1",
            "patient_id": "P1",
            "site_id": "S1",
            "label": "A",
            "metadata": {"age": 10, "flag": True},
        },
        {
            "case_id": "C2",
            "patient_id": "P2",
            "site_id": "S1",
            "label": "B",
            "metadata": {"age": 20},
        },
    ]
    single_site = audit_cohort_integrity(mapping_rows)
    assert single_site.sites == ("S1",)
    assert single_site.max_prevalence_spread == 0.0
    assert single_site.prevalence_shift_flagged is False
    assert single_site.findings == ()
    age = single_site.numeric_covariate_shift["age"]
    assert age.max_abs_smd is None
    assert age.max_smd_site_pair is None
    assert dict(age.pairwise_smd) == {}
    assert age.site_stats["S1"].mean == 15.0
    payload = _json_payload(single_site)
    assert payload["numeric_covariate_shift"]["age"]["max_abs_smd"] is None
    assert payload["numeric_covariate_shift"]["age"]["max_smd_site_pair"] is None
    assert "- No findings." in single_site.to_markdown()


def test_numeric_covariate_stats_smd_shift_and_zero_variance_regimes() -> None:
    metadata_rows = [
        {
            "measure": 1.0,
            "mild": 0.0,
            "constant": 5.0,
            "offset": 1.0,
            "offset_pos": 2.0,
            "with_inf": 1.0,
            "site_empty": float("inf"),
            "text": "x",
            "all_missing": None,
        },
        {
            "measure": 2.0,
            "mild": 1.0,
            "constant": 5.0,
            "offset": 1.0,
            "offset_pos": 2.0,
            "with_inf": float("inf"),
            "site_empty": float("inf"),
            "text": "y",
            "all_missing": None,
        },
        {
            "measure": 3.0,
            "mild": 2.0,
            "constant": 5.0,
            "offset": 1.0,
            "offset_pos": 2.0,
            "with_inf": 3.0,
            "site_empty": float("inf"),
            "text": "z",
            "all_missing": None,
        },
        {
            "measure": 4.0,
            "mild": 0.1,
            "constant": 5.0,
            "offset": 2.0,
            "offset_pos": 1.0,
            "with_inf": 2.0,
            "site_empty": 1.0,
            "text": "x",
            "all_missing": None,
        },
        {
            "measure": 5.0,
            "mild": 1.1,
            "constant": 5.0,
            "offset": 2.0,
            "offset_pos": 1.0,
            "with_inf": 4.0,
            "site_empty": 2.0,
            "text": "y",
            "all_missing": None,
        },
        {
            "measure": 6.0,
            "mild": 2.1,
            "constant": 5.0,
            "offset": 2.0,
            "offset_pos": 1.0,
            "with_inf": 6.0,
            "site_empty": 3.0,
            "text": "z",
            "all_missing": None,
        },
    ]
    labels = ["A", "A", "B", "A", "A", "B"]
    sites = ["S1", "S1", "S1", "S2", "S2", "S2"]
    rows = [
        CohortRow(
            f"C{index + 1}",
            f"P{index + 1}",
            site_id=sites[index],
            label=labels[index],
            metadata=metadata_rows[index],
        )
        for index in range(6)
    ]
    result = audit_cohort_integrity(rows)
    assert result.metadata_columns == (
        "all_missing",
        "constant",
        "measure",
        "mild",
        "offset",
        "offset_pos",
        "site_empty",
        "text",
        "with_inf",
    )
    assert set(result.numeric_covariate_shift) == {
        "constant",
        "measure",
        "mild",
        "offset",
        "offset_pos",
        "site_empty",
        "with_inf",
    }
    measure = result.numeric_covariate_shift["measure"]
    s1_stats = measure.site_stats["S1"]
    s2_stats = measure.site_stats["S2"]
    assert s1_stats.n_finite == 3
    assert s1_stats.median == 2.0
    assert s1_stats.iqr == pytest.approx(1.0)
    assert s1_stats.mean == 2.0
    assert s1_stats.std == pytest.approx(math.sqrt(2 / 3))
    assert s2_stats.median == 5.0
    assert s2_stats.iqr == pytest.approx(1.0)
    assert s2_stats.mean == 5.0
    assert s2_stats.std == pytest.approx(math.sqrt(2 / 3))
    expected_measure_smd = -3.0 / math.sqrt(2 / 3)
    assert measure.pairwise_smd["S1|S2"] == pytest.approx(expected_measure_smd)
    assert measure.max_abs_smd == pytest.approx(abs(expected_measure_smd))
    assert measure.max_smd_site_pair == ("S1", "S2")

    mild = result.numeric_covariate_shift["mild"]
    assert mild.pairwise_smd["S1|S2"] == pytest.approx(-0.1 / math.sqrt(2 / 3))
    assert mild.max_abs_smd is not None
    assert mild.max_abs_smd < 0.2

    constant = result.numeric_covariate_shift["constant"]
    assert constant.pairwise_smd["S1|S2"] == 0.0
    assert constant.max_abs_smd == 0.0

    offset = result.numeric_covariate_shift["offset"]
    assert math.isinf(cast(float, offset.pairwise_smd["S1|S2"]))
    assert cast(float, offset.pairwise_smd["S1|S2"]) < 0
    assert offset.max_abs_smd == math.inf
    assert offset.max_smd_site_pair == ("S1", "S2")

    offset_pos = result.numeric_covariate_shift["offset_pos"]
    assert cast(float, offset_pos.pairwise_smd["S1|S2"]) == math.inf
    assert offset_pos.max_abs_smd == math.inf

    with_inf = result.numeric_covariate_shift["with_inf"]
    assert with_inf.site_stats["S1"].n_finite == 2
    assert with_inf.site_stats["S1"].mean == 2.0
    assert with_inf.site_stats["S1"].std == pytest.approx(1.0)

    site_empty = result.numeric_covariate_shift["site_empty"]
    assert site_empty.site_stats["S1"].n_finite == 0
    assert site_empty.site_stats["S1"].median is None
    assert site_empty.site_stats["S1"].iqr is None
    assert site_empty.site_stats["S1"].mean is None
    assert site_empty.site_stats["S1"].std is None
    assert site_empty.site_stats["S2"].n_finite == 3
    assert dict(site_empty.pairwise_smd) == {}
    assert site_empty.max_abs_smd is None
    assert site_empty.max_smd_site_pair is None

    shift_findings = [f for f in result.findings if f.code == "site_covariate_shift"]
    assert len(shift_findings) == 4
    assert all(f.severity == "warning" for f in shift_findings)
    assert any("measure" in f.message and "3.674" in f.message for f in shift_findings)
    assert any("offset" in f.message and "inf" in f.message for f in shift_findings)
    assert not any("mild" in f.message for f in shift_findings)

    payload = _json_payload(result)
    serialized_offset = payload["numeric_covariate_shift"]["offset"]
    assert serialized_offset["max_abs_smd"] is None
    assert serialized_offset["pairwise_smd"]["S1|S2"] is None
    serialized_offset_pos = payload["numeric_covariate_shift"]["offset_pos"]
    assert serialized_offset_pos["max_abs_smd"] is None
    assert serialized_offset_pos["pairwise_smd"]["S1|S2"] is None
    assert payload["numeric_covariate_shift"]["measure"]["max_abs_smd"] == pytest.approx(
        abs(expected_measure_smd)
    )
    markdown = result.to_markdown()
    assert "| offset | S1\\|S2 | -inf |" in markdown
    assert "| offset_pos | S1\\|S2 | inf |" in markdown

    measure_threshold = measure.max_abs_smd
    assert measure_threshold is not None
    boundary = audit_cohort_integrity(rows, max_smd_warning=measure_threshold)
    assert "site_covariate_shift" in _codes(boundary)

    three_site_rows = [
        {"case_id": "C1", "patient_id": "P1", "site_id": "S1", "metadata": {"v": 1}},
        {"case_id": "C2", "patient_id": "P2", "site_id": "S1", "metadata": {"v": 2}},
        {"case_id": "C3", "patient_id": "P3", "site_id": "S2", "metadata": {"v": 1}},
        {"case_id": "C4", "patient_id": "P4", "site_id": "S2", "metadata": {"v": 2}},
        {"case_id": "C5", "patient_id": "P5", "site_id": "S3", "metadata": {"v": 10}},
        {"case_id": "C6", "patient_id": "P6", "site_id": "S3", "metadata": {"v": 12}},
    ]
    three = audit_cohort_integrity(three_site_rows)
    summary = three.numeric_covariate_shift["v"]
    assert set(summary.pairwise_smd) == {"S1|S2", "S1|S3", "S2|S3"}
    assert summary.pairwise_smd["S1|S2"] == 0.0
    assert summary.max_smd_site_pair == ("S1", "S3")
    assert summary.max_abs_smd == pytest.approx(abs((1.5 - 11.0) / math.sqrt((0.25 + 1.0) / 2.0)))
    assert _codes(three) == ["site_covariate_shift"]


def test_row_serialization_json_safety_and_immutability() -> None:
    class _Custom:
        def __str__(self) -> str:
            return "custom"

    row = CohortRow(
        case_id="C1",
        patient_id="P1",
        site_id="S1",
        timepoint=float("nan"),
        label=np.float64(1.5),
        secondary_labels={"b": float("inf"), "a": np.int64(3)},
        metadata={
            "none": None,
            "str": "x",
            "bool": True,
            "np_bool": np.bool_(False),
            "int": np.int64(7),
            "float_nan": float("nan"),
            "float_inf": np.float64("inf"),
            "map": {"k": (1, 2)},
            "list": [1.0],
            "tuple": (np.float64(2.5),),
            "array": np.array([1, 2], dtype=np.int64),
            "set": {"b", "a"},
            "frozenset": frozenset({2, 1}),
            "obj": _Custom(),
        },
    )
    payload = row.to_dict()
    assert payload["timepoint"] is None
    assert payload["label"] == 1.5
    assert payload["secondary_labels"] == {"a": 3, "b": None}
    metadata = payload["metadata"]
    assert metadata["none"] is None
    assert metadata["np_bool"] is False
    assert metadata["int"] == 7
    assert metadata["float_nan"] is None
    assert metadata["float_inf"] is None
    assert metadata["map"] == {"k": [1, 2]}
    assert metadata["array"] == [1, 2]
    assert metadata["set"] == ["a", "b"]
    assert metadata["frozenset"] == [1, 2]
    assert metadata["obj"] == "custom"
    assert json.loads(json.dumps(payload, allow_nan=False)) == payload

    with pytest.raises(FrozenInstanceError):
        cast(Any, row).case_id = "C2"
    mutable_metadata = cast(Any, row.metadata)
    with pytest.raises(TypeError):
        mutable_metadata["new"] = 1
    assert not hasattr(row, "__dict__")

    case_ids = ["C1", "C2"]
    site_ids = ["S1"]
    cluster = PatientCluster(
        cast(Any, "P1"),
        cast(Any, case_ids),
        cast(Any, site_ids),
        2,
        cast(Any, {"t": 2}),
        1,
        0,
        False,
    )
    case_ids.append("C3")
    site_ids.append("S2")
    assert cluster.case_ids == ("C1", "C2")
    assert cluster.site_ids == ("S1",)
    covariate = CovariateShiftSummary(
        cast(Any, "age"),
        cast(Any, {}),
        cast(Any, {}),
        0.0,
        cast(Any, ["S1", "S2"]),
    )
    assert covariate.max_smd_site_pair == ("S1", "S2")


def test_markdown_escapes_table_cells_and_pipe_tokens() -> None:
    result = audit_cohort_integrity(
        [
            {
                "case_id": "C1",
                "patient_id": "P1",
                "site_id": "S|1",
                "label": "A|B",
            }
        ]
    )
    markdown = result.to_markdown()
    assert "S\\|1" in markdown
    assert "A\\|B" in markdown
    assert result.findings == ()


def test_validation_errors_for_rows_containers_and_thresholds() -> None:
    bad_row_inputs: list[Any] = [
        "not-a-row-sequence",
        b"bytes",
        {},
        None,
        123,
        [123],
        [{}],
        [{"case_id": "C1"}],
        [{"patient_id": "P1"}],
        [{"case_id": "", "patient_id": "P1"}],
        [{"case_id": "C1", "patient_id": None}],
        [{"case_id": "C1", "patient_id": "P1", "metadata": []}],
        [{"case_id": "C1", "patient_id": "P1", "secondary_labels": None}],
    ]
    for bad_rows in bad_row_inputs:
        with pytest.raises(InputError):
            audit_cohort_integrity(bad_rows)

    bad_row_kwargs: list[dict[str, Any]] = [
        {"case_id": "", "patient_id": "P1"},
        {"case_id": "C1", "patient_id": "  "},
        {"case_id": "C1", "patient_id": "P1", "site_id": 123},
        {"case_id": "C1", "patient_id": "P1", "timepoint": True},
        {"case_id": "C1", "patient_id": "P1", "timepoint": object()},
        {"case_id": "C1", "patient_id": "P1", "secondary_labels": []},
        {"case_id": "C1", "patient_id": "P1", "metadata": []},
        {"case_id": "C1", "patient_id": "P1", "metadata": {1: "x"}},
        {"case_id": "C1", "patient_id": "P1", "secondary_labels": {" ": "x"}},
    ]
    for kwargs in bad_row_kwargs:
        with pytest.raises(InputError):
            CohortRow(**kwargs)

    bad_options: list[dict[str, Any]] = [
        {"max_cases_per_patient_warning": 0},
        {"max_cases_per_patient_warning": True},
        {"max_cases_per_patient_warning": "3"},
        {"max_patient_share_warning": -0.1},
        {"max_patient_share_warning": 1.1},
        {"max_patient_share_warning": float("nan")},
        {"max_patient_share_warning": True},
        {"max_patient_share_warning": "0.5"},
        {"max_missingness_gap": -1.0},
        {"max_label_discordance": 2.0},
        {"max_prevalence_spread": float("inf")},
        {"max_smd_warning": -0.1},
        {"max_smd_warning": float("nan")},
        {"max_smd_warning": True},
        {"max_smd_warning": "0.2"},
        {"placeholder_ids": 123},
        {"placeholder_ids": [""]},
        {"placeholder_ids": [1]},
    ]
    for options in bad_options:
        with pytest.raises(InputError):
            audit_cohort_integrity([], **options)
