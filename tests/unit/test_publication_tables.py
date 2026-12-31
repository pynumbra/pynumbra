# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pynumbra.artifacts.report import build_audit_report
from pynumbra.artifacts.tables import (
    PublicationTable,
    build_table1_cohort_summary,
    build_table2_evaluation_summary,
    escape_latex,
    export_publication_table,
    export_table_docx,
)
from pynumbra.core.cohort_audit import CohortRow, audit_cohort_integrity
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError
from pynumbra.evaluation.external import evaluate_site_classification, evaluate_site_survival
from pynumbra.evaluation.instance_segmentation import (
    CohortInstanceSegmentationResult,
    SizeBinInstanceMetrics,
)


def test_escape_latex_single_pass_no_double_escape() -> None:
    raw = r"A & B 50% $10 #1 _id {x} ~ ^ \end"
    escaped = escape_latex(raw)
    assert escaped == (
        r"A \& B 50\% \$10 \#1 \_id \{x\} \textasciitilde{} \textasciicircum{} \textbackslash{}end"
    )
    assert escape_latex("") == ""


def test_publication_table_formats_and_validation(tmp_path: Path) -> None:
    tbl = PublicationTable(
        table_id="tbl_demo",
        title="Demo & Balance (50%)",
        caption="Cohort_Summary #1",
        headers=("Var_Name", "Site & A", "Cost ($)"),
        rows=(("Age_y", "60.0 [50.0-70.0]", "10%"), ("Count", "<5", r"a\b")),
        footnotes=("Footnote #1: 50% threshold.",),
        small_cell_k=5,
    )
    assert json.loads(json.dumps(tbl.to_dict(), allow_nan=False))["table_id"] == "tbl_demo"
    csv_text = tbl.to_csv()
    assert "Var_Name,Site & A,Cost ($)\n" in csv_text
    assert "Count,<5,a\\b\n" in csv_text

    md_text = tbl.to_markdown()
    assert "### Demo & Balance (50%)" in md_text
    assert "| Var_Name | Site & A | Cost ($) |" in md_text
    assert "_Footnote #1: 50% threshold._" in md_text

    tex_text = tbl.to_latex()
    assert r"\toprule" in tex_text
    assert r"\midrule" in tex_text
    assert r"\bottomrule" in tex_text
    assert r"\caption{Cohort\_Summary \#1}" in tex_text
    assert r"Var\_Name & Site \& A & Cost (\$)" in tex_text
    assert r"Count & <5 & a\textbackslash{}b \\" in tex_text

    written = export_publication_table(tbl, tmp_path, formats=("csv", "md", "tex"))
    assert set(written) == {"csv", "md", "tex"}
    for p in written.values():
        assert p.exists()

    with pytest.raises(InputError, match="already exists"):
        export_publication_table(tbl, tmp_path, formats=("csv",), overwrite=False)
    with pytest.raises(InputError, match="Unsupported table format"):
        export_publication_table(tbl, tmp_path, formats=("xlsx",))
    with pytest.raises(InputError, match="at least one"):
        export_publication_table(tbl, tmp_path, formats=())

    with pytest.raises(ContractViolationError):
        PublicationTable(table_id="bad_row", title="T", headers=("A", "B"), rows=(("only_one",),))
    with pytest.raises(ContractViolationError):
        PublicationTable(table_id="empty_hdr", title="T", headers=(), rows=())
    with pytest.raises(ContractViolationError):
        PublicationTable(table_id="bad_title", title="   ", headers=("A",), rows=(("1",),))

    # export_publication_table directory target rejections.
    file_dest = tmp_path / "as_file"
    file_dest.write_text("x", encoding="utf-8")
    with pytest.raises(InputError, match="not a directory"):
        export_publication_table(tbl, file_dest)
    dir_parent = tmp_path / "dir_conflict"
    dir_as_csv = dir_parent / "tbl_demo.csv"
    dir_as_csv.mkdir(parents=True)
    with pytest.raises(InputError, match="directory"):
        export_publication_table(tbl, dir_parent, formats=("csv",), overwrite=True)


def test_build_table1_feature_table_and_smd_math() -> None:
    # Site A: [0, 2, 4, 6, 8, 10] mean=5, std(ddof=0)=sqrt(35/3)
    # Site B: [10, 12, 14, 16, 18, 20] mean=15, std(ddof=0)=sqrt(35/3)
    # Exact SMD = |15 - 5| / sqrt(35/3) = 10 / 3.415650255... = 2.9277 -> 2.928
    vals = np.array(
        [
            [0.0, 1.0],
            [2.0, np.nan],
            [4.0, 3.0],
            [6.0, 4.0],
            [8.0, 5.0],
            [10.0, 6.0],
            [10.0, 7.0],
            [12.0, 8.0],
            [14.0, 9.0],
            [16.0, 10.0],
            [18.0, 11.0],
            [20.0, 12.0],
        ],
        dtype=np.float64,
    )
    ft = FeatureTable(
        modality="clinical",
        sample_ids=tuple(f"CASE_{i:02d}" for i in range(12)),
        patient_ids=tuple(f"PAT_{i:02d}" for i in range(12)),
        feature_names=("age", "biomarker"),
        values=vals,
    )
    sites = ["SITE_A"] * 6 + ["SITE_B"] * 6
    cat = {"stage": ["early"] * 2 + ["late"] * 4 + ["early"] * 6}

    t1 = build_table1_cohort_summary(
        ft,
        site_ids=sites,
        categorical=cat,
        continuous_format="both",
        small_cell_k=5,
        decimals=2,
    )
    assert t1.headers == ("Characteristic", "Overall", "SITE_A", "SITE_B", "Max |SMD|")
    rows_by_key = {r[0]: r for r in t1.rows}
    assert rows_by_key["age"][-1] == "2.928"
    # Stage early in SITE_A has count 2 -> masked as <5 with complementary risk warning.
    assert rows_by_key["stage: early"][2] == "<5"
    assert any(f.code == "privacy_small_cell_suppressed" for f in t1.findings)
    assert any(f.code == "privacy_complementary_suppression_risk" for f in t1.findings)
    # Missing biomarker count=1 -> masked as <5.
    assert rows_by_key["  Missing (biomarker)"][1] == "<5"

    # small_cell_k=0 disables suppression.
    t1_raw = build_table1_cohort_summary(
        ft, site_ids=sites, categorical=cat, continuous_format="mean_sd", small_cell_k=0
    )
    rows_raw = {r[0]: r for r in t1_raw.rows}
    assert rows_raw["stage: early"][2] == "2 (33.3%)"
    assert t1_raw.findings == ()

    # CA-001: sibling percentages omitted when a row/column has a suppressed small cell.
    assert rows_by_key["stage: early"][3] == "6"
    assert "%" not in rows_by_key["stage: late"][2]
    assert "%" not in rows_by_key["  Missing (biomarker)"][1]
    assert t1.suppressed_cell_count >= 2

    # CA-004: LaTeX \label emits literal underscores without \_.
    t1_tex = t1.to_latex()
    assert r"\label{tab:table1_cohort_summary}" in t1_tex
    assert r"\label{tab:table1\_cohort\_summary}" not in t1_tex
    with pytest.raises(ContractViolationError, match="LaTeX label"):
        t1.to_latex(label="bad label$")

    # CA-001 & CA-009: CohortAuditResult suppresses small implied missingness rates,
    # omits sibling percentages in columns with suppressed cells, shows per-site N,
    # and computes weighted_mean over valid finite-mean sites only.
    ca_rows = [
        CohortRow(
            case_id=f"CASE_{i:02d}",
            patient_id=f"PAT_{i:02d}",
            site_id="SITE_A",
            label=(0 if i == 0 else 1),
            metadata={"age": (None if i == 0 else float(50 + i))},
        )
        for i in range(20)
    ] + [
        CohortRow(
            case_id=f"CASE_{20 + i:02d}",
            patient_id=f"PAT_{20 + i:02d}",
            site_id="SITE_B",
            label=(0 if i == 0 else 1),
            metadata={"age": float(60 + i)},
        )
        for i in range(3)
    ]
    ca_audit = audit_cohort_integrity(ca_rows)
    t1_ca = build_table1_cohort_summary(ca_audit, small_cell_k=5)
    ca_by_key = {r[0]: r for r in t1_ca.rows}
    assert ca_by_key["Samples (N)"][1] == "23"
    assert ca_by_key["Samples (N)"][2] == "20"
    assert ca_by_key["Samples (N)"][3] == "<5"
    # CA-012: omit '(n=22)' so Samples (N) - valid_n cannot invert masked Missing: age='<5'.
    assert "(n=22)" not in ca_by_key["age"][1]
    assert ca_by_key["age"][1].startswith("mean ")
    assert any("Valid sample counts (n) omitted" in note for note in t1_ca.footnotes)
    assert ca_by_key["Class: 0"][2] == "<5"
    assert ca_by_key["Class: 1"][2] == "19"  # no "(95.0%)" back-calculation leak
    assert ca_by_key["Missing: age"][1] == "<5"
    assert ca_by_key["Missing: age"][2] == "<5"
    assert "5.0%" not in ca_by_key["Missing: age"][2]
    assert "4.3%" not in ca_by_key["Missing: age"][1]

    # CA-008: categorical missingness routes through suppress_small_cells with findings.
    t1_cat_miss = build_table1_cohort_summary(
        {
            "continuous": {"x": list(range(12))},
            "categorical": {"stage": [None, *(["early"] * 5), *(["late"] * 6)]},
            "site_ids": ["SITE_A"] * 6 + ["SITE_B"] * 6,
        },
        small_cell_k=5,
    )
    cm_by_key = {r[0]: r for r in t1_cat_miss.rows}
    assert cm_by_key["  Missing (stage)"][2] == "<5"
    assert any(f.code == "privacy_small_cell_suppressed" for f in t1_cat_miss.findings)
    assert any(f.code == "privacy_complementary_suppression_risk" for f in t1_cat_miss.findings)

    # CA-009: weighted_mean ignores sites whose mean is None/non-finite.
    t1_wm = build_table1_cohort_summary(
        {
            "sites": ["SITE_A", "SITE_B"],
            "n_rows": 20,
            "n_unique_patients": 20,
            "numeric_covariate_shift": {
                "score": {
                    "site_stats": {
                        "SITE_A": {
                            "n_finite": 10,
                            "mean": 4.0,
                            "median": 4.0,
                            "iqr": 1.0,
                            "std": 1.0,
                        },
                        "SITE_B": {
                            "n_finite": 10,
                            "mean": None,
                            "median": None,
                            "iqr": None,
                            "std": None,
                        },
                    },
                    "max_abs_smd": None,
                }
            },
            "overall_missingness": {"score": 0.5},
            "site_missingness": {"SITE_A": {"score": 0.0}, "SITE_B": {"score": 1.0}},
        },
        small_cell_k=5,
    )
    wm_row = {r[0]: r for r in t1_wm.rows}["score"]
    assert wm_row[1] == "mean 4.00 (n=10)"

    # CohortAuditResult direct input in all continuous formats.
    audit_rows = [
        CohortRow(
            case_id=f"CASE_{i:02d}",
            patient_id=f"PAT_{i:02d}",
            site_id="SITE_A" if i < 6 else "SITE_B",
            label=int(i % 2 == 0),
            metadata={"score": float(i), "const_val": 5.0},
        )
        for i in range(12)
    ]
    cohort_audit = audit_cohort_integrity(audit_rows)
    for cfmt in ("median_iqr", "mean_sd", "both"):
        t1_audit = build_table1_cohort_summary(cohort_audit, small_cell_k=5, continuous_format=cfmt)
        assert "SITE_A" in t1_audit.headers
        assert "Max |SMD|" in t1_audit.headers

    # Unstratified categorical with small cell and missing values.
    t1_single = build_table1_cohort_summary(
        {
            "continuous": {"x": [1.0, 2.0, np.nan, 4.0, 5.0, 6.0]},
            "categorical": {"g": ["a", "a", None, "b", "b", "b"]},
        },
        small_cell_k=5,
        continuous_format="median_iqr",
    )
    assert any(r[1] == "<5" for r in t1_single.rows)
    assert any("Missing (g)" in r[0] for r in t1_single.rows)

    # Stratified categorical with missing values and constant-variance continuous col.
    t1_rows = build_table1_cohort_summary(
        {
            "rows": [
                {
                    "patient_id": f"PAT_{i}",
                    "site_id": "SITE_A" if i < 5 else "SITE_B",
                    "age": 50 + i,
                    "const_a": 1.0,
                    "grp": None if i == 0 else ("x" if i < 3 else "y"),
                }
                for i in range(10)
            ]
        },
        small_cell_k=5,
    )
    assert any(r[0] == "age" for r in t1_rows.rows)
    assert any("Missing (grp)" in r[0] for r in t1_rows.rows)
    assert any(r[0] == "const_a" and r[-1] == "0.000" for r in t1_rows.rows)

    # Input rejections.
    with pytest.raises(InputError, match="length"):
        build_table1_cohort_summary(ft, site_ids=["SITE_A"])
    with pytest.raises(InputError, match="observation"):
        build_table1_cohort_summary({"continuous": {}, "categorical": {}})
    with pytest.raises(InputError, match="non-empty"):
        build_table1_cohort_summary({"rows": []})
    with pytest.raises(InputError, match="Unsupported continuous_format"):
        build_table1_cohort_summary(ft, continuous_format="bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        build_table1_cohort_summary(object())


def test_build_table2_all_live_result_types() -> None:
    rng = np.random.default_rng(7)
    n = 40
    y = np.array([0, 1] * (n // 2), dtype=np.int64)
    p = np.clip(0.2 + 0.6 * y + rng.normal(0.0, 0.12, size=n), 0.01, 0.99)
    sites = ["SITE_A"] * 20 + ["SITE_B"] * 20
    pids = [f"PAT_{i:03d}" for i in range(n)]

    site_cls = evaluate_site_classification(y, p, sites, patient_ids=pids, n_bootstrap=50, seed=42)
    times = np.linspace(1.0, 36.0, n)
    events = y.copy()
    risk = p.copy()
    site_surv = evaluate_site_survival(
        times, events, risk, sites, horizon_time=18.0, n_bootstrap=50, seed=42
    )
    seg = CohortInstanceSegmentationResult(
        precision=0.90,
        recall=0.80,
        f1_score=0.847,
        mean_false_positives_per_case=0.5,
        mean_abs_count_error=0.5,
        count_bias=0.0,
        total_volume_mae_cc=1.2,
        total_volume_bias_cc=0.1,
        mean_penalized_instance_dice=0.78,
        size_stratified={
            "all": SizeBinInstanceMetrics(
                bin_label="all",
                min_mm=0.0,
                max_mm=100.0,
                reference_count=20,
                true_positives=16,
                false_negatives=4,
                false_positives=2,
                sensitivity=0.8,
                precision=16 / 18,
                f1_score=32 / 38,
                mean_matched_dice=0.82,
            )
        },
        n_cases=4,
        n_patients=4,
        f1_score_ci_low=0.75,
        f1_score_ci_high=0.92,
        mean_penalized_instance_dice_ci_low=0.70,
        mean_penalized_instance_dice_ci_high=0.86,
        findings=(),
    )
    report = build_audit_report(
        report_id="rep_tbl2",
        title="Evaluation Report",
        task_type="classification",
        site_classification=site_cls,
        site_survival=site_surv,
        calibration={
            "n_samples": 40,
            "brier_score": 0.14,
            "expected_calibration_error": 0.05,
            "oe_ratio": 1.02,
            "calibration_intercept": 0.01,
            "calibration_slope": 0.98,
        },
        survival_calibration={
            "n_samples": 40,
            "ipcw_brier_score": 0.16,
            "oe_ratio": 0.99,
            "calibration_intercept": -0.02,
            "calibration_slope": 1.03,
        },
        external_validation={
            "reference_site_name": "SITE_A",
            "comparisons": {
                "SITE_B": {
                    "auroc": {
                        "external_n_patients": 20,
                        "delta_mean": -0.02,
                        "delta_ci_low": -0.08,
                        "delta_ci_high": 0.04,
                    }
                }
            },
        },
        perturbation_stability={
            "n_samples": 40,
            "spearman_rho": 0.92,
            "icc_agreement": 0.88,
            "reclassification_rate": 0.05,
        },
        decision_flip_audit={"n_cases": 40, "flip_rate": 0.075},
    )

    t2 = build_table2_evaluation_summary(
        [
            report,
            site_cls,
            site_surv,
            seg,
            {
                "rows": [
                    {
                        "model": "M1",
                        "n": 3,
                        "metric": "AUC",
                        "value": 0.85,
                        "ci_low": 0.78,
                        "ci_high": 0.91,
                    }
                ]
            },
        ],
        small_cell_k=5,
        decimals=3,
    )
    metrics = [r[3] for r in t2.rows]
    assert "AUROC" in metrics
    assert "C-index" in metrics
    assert "F1 Score" in metrics
    assert "AUC" in metrics
    # seg n_cases=4 and mapping n=3 are masked as <5.
    assert any(r[2] == "<5" for r in t2.rows if r[3] == "F1 Score")
    assert any(r[4] == "0.850 (0.780-0.910)" for r in t2.rows)
    assert any("AuditReport digest=" in note for note in t2.footnotes)

    with pytest.raises(InputError, match="at least one"):
        build_table2_evaluation_summary([])
    with pytest.raises(ContractViolationError):
        build_table2_evaluation_summary({"unrelated": 1})
    # Unstratified missingness and continuous formatting branches.
    t1_cohort_edge = build_table1_cohort_summary(
        {
            "sites": ["SITE_A", "SITE_B"],
            "n_rows": 12,
            "n_unique_patients": 12,
            "numeric_covariate_shift": {
                "empty_var": {"site_stats": {}, "max_abs_smd": None},
                "partial_var": {
                    "site_stats": {
                        "SITE_A": {"n_finite": 0},
                        "SITE_B": {
                            "n_finite": 6,
                            "median": 2.0,
                            "iqr": 1.0,
                            "mean": 2.1,
                            "std": 0.5,
                        },
                    },
                    "max_abs_smd": None,
                },
            },
            "site_class_counts": {"SITE_A": {"0": 2, "1": 4}, "SITE_B": {"0": 3, "1": 3}},
            "overall_missingness": {"partial_var": 0.5},
            "site_missingness": {"SITE_A": {"partial_var": 1.0}, "SITE_B": {"partial_var": 0.0}},
        },
        small_cell_k=5,
        continuous_format="both",
    )
    assert any(r[0] == "empty_var" for r in t1_cohort_edge.rows)
    assert any(r[0] == "partial_var" and r[2] == "N/A" for r in t1_cohort_edge.rows)

    # Empty audit report emits honest N/A row.
    empty_rep = build_audit_report(report_id="empty_r", title="Empty", task_type="classification")
    assert build_table2_evaluation_summary(empty_rep).rows[0][4] == "N/A"
    # Non-finite value & missing CI formatting.
    t2_na = build_table2_evaluation_summary(
        {"rows": [{"model": "M", "metric": "X", "value": None, "n": None}]}
    )
    assert t2_na.rows[0][4] == "N/A"
    # External validation skips non-mapping comparison entries safely.
    t2_ext_skip = build_table2_evaluation_summary(
        {
            "schema": "pynumbra.audit_report",
            "sections": {
                "external_validation": {
                    "comparisons": {"BAD_SITE": "skip", "SITE_B": {"m": "skip"}}
                },
                "site_classification": {
                    "pooled_auroc": 0.8,
                    "n_samples": 10,
                    "site_summaries": [{"site_id": "SITE_A", "n_samples": 10, "auroc": 0.8}],
                },
            },
        }
    )
    assert any(r[3] == "AUROC" for r in t2_ext_skip.rows)


def test_export_table_docx_missing_dependency_and_metadata_strip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tbl = PublicationTable(
        table_id="docx_demo",
        title="Demo Table",
        caption="Demo caption",
        headers=("A", "B"),
        rows=(("1", "2"),),
        footnotes=("Note",),
    )

    real_import = importlib.import_module

    def _raise_docx(name: str, package: str | None = None) -> object:
        if name == "docx":
            raise ImportError("No module named 'docx'")
        return real_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _raise_docx)
    with pytest.raises(UnsupportedInputError, match="python-docx"):
        tbl.write_docx(tmp_path / "out.docx")

    # Mock python-docx to verify metadata stripping & atomic write path.
    captured: dict[str, object] = {}

    class _FakeProps:
        author = "alice"
        last_modified_by = "alice"
        title = ""
        subject = "secret"
        comments = "secret"
        keywords = "secret"

    class _FakeCell:
        def __init__(self) -> None:
            self.text = ""

    class _FakeRow:
        def __init__(self, cols: int) -> None:
            self.cells = [_FakeCell() for _ in range(cols)]

    class _FakeTable:
        def __init__(self, rows: int, cols: int) -> None:
            self.rows = [_FakeRow(cols) for _ in range(rows)]

    class _FakeDoc:
        def __init__(self) -> None:
            self.core_properties = _FakeProps()
            captured["props"] = self.core_properties

        def add_heading(self, text: str, level: int = 1) -> None:
            captured["heading"] = (text, level)

        def add_paragraph(self, text: str) -> None:
            captured.setdefault("paras", []).append(text)  # type: ignore[union-attr]

        def add_table(self, rows: int, cols: int) -> _FakeTable:
            t = _FakeTable(rows, cols)
            captured["table"] = t
            return t

        def save(self, path: str) -> None:
            Path(path).write_bytes(b"PK\x03\x04fake-docx")

    fake_mod = SimpleNamespace(Document=_FakeDoc)
    monkeypatch.setitem(sys.modules, "docx", fake_mod)
    monkeypatch.setattr(importlib, "import_module", real_import)

    out_path = export_table_docx(tbl, tmp_path / "clean.docx")
    assert out_path.exists()
    with pytest.raises(InputError, match="already exists"):
        export_table_docx(tbl, out_path, overwrite=False)
    with pytest.raises(InputError, match="directory"):
        export_table_docx(tbl, tmp_path, overwrite=True)
    # Also exercise export_publication_table(..., formats=("docx",)).
    docx_written = export_publication_table(tbl, tmp_path / "docx_dir", formats=("docx",))
    assert docx_written["docx"].exists()
    props = captured["props"]
    assert props.author == ""  # type: ignore[attr-defined]
    assert props.last_modified_by == ""  # type: ignore[attr-defined]
    assert props.subject == ""  # type: ignore[attr-defined]
    assert props.comments == ""  # type: ignore[attr-defined]
    assert props.keywords == ""  # type: ignore[attr-defined]
    assert out_path.read_bytes() == b"PK\x03\x04fake-docx"


def _read_docx_parts(path: Path) -> tuple[dict[str, str], list[list[str]]]:
    """Return raw zip XML parts (as text) and table cell text read back via python-docx."""
    import zipfile

    docx = pytest.importorskip("docx")
    with zipfile.ZipFile(path) as zf:
        assert zf.testzip() is None
        parts = {
            name: zf.read(name).decode("utf-8")
            for name in ("docProps/core.xml", "docProps/app.xml", "word/document.xml")
        }
    doc = docx.Document(str(path))
    assert len(doc.tables) == 1
    grid = [[cell.text for cell in row.cells] for row in doc.tables[0].rows]
    return parts, grid


def test_export_table_docx_real_python_docx_roundtrip_and_metadata_hygiene(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real python-docx export of Table 1 and Table 2 (ADR-0030 UR-001)."""
    import getpass
    import platform
    import socket

    pytest.importorskip("docx")

    vals = np.array(
        [[float(i), float(i % 3)] for i in range(12)],
        dtype=np.float64,
    )
    ft = FeatureTable(
        modality="clinical",
        sample_ids=tuple(f"CASE_{i:02d}" for i in range(12)),
        patient_ids=tuple(f"PAT_{i:02d}" for i in range(12)),
        feature_names=("age", "biomarker"),
        values=vals,
    )
    sites = ["SITE_A"] * 6 + ["SITE_B"] * 6
    cat = {"stage": ["early"] * 2 + ["late"] * 4 + ["early"] * 6}
    t1 = build_table1_cohort_summary(ft, site_ids=sites, categorical=cat, small_cell_k=5)
    t2 = build_table2_evaluation_summary(
        [
            {
                "rows": [
                    {
                        "model": "M1",
                        "n": 3,
                        "metric": "AUC",
                        "value": 0.85,
                        "ci_low": 0.78,
                        "ci_high": 0.91,
                    }
                ]
            }
        ],
        small_cell_k=5,
        decimals=3,
    )

    # Identifiers that must never appear in exported package metadata.
    leak_terms = {
        "python-docx",
        getpass.getuser(),
        socket.gethostname(),
        platform.node(),
        str(tmp_path),
        str(Path.home()),
        "/Users/",
        "/home/",
        "C:\\Users",
    }
    leak_terms = {t for t in leak_terms if t}

    for name, table in (("table1", t1), ("table2", t2)):
        out = table.write_docx(tmp_path / f"{name}.docx")
        assert out.exists()
        parts, grid = _read_docx_parts(out)

        # Headers, rows (including small-cell suppression), and footnotes round-trip.
        assert tuple(grid[0]) == table.headers
        assert [tuple(r) for r in grid[1:]] == [tuple(r) for r in table.rows]
        document_xml = parts["word/document.xml"]
        assert table.title in document_xml
        for note in table.footnotes:
            assert note.replace("&", "&amp;").replace("<", "&lt;") in document_xml
        assert any("<5" in cell for row in grid[1:] for cell in row)
        assert "&lt;5" in document_xml

        # Core/extended properties carry no author, host, path, or tool identity.
        core_xml = parts["docProps/core.xml"]
        app_xml = parts["docProps/app.xml"]
        assert "<dc:creator></dc:creator>" in core_xml
        assert "<cp:lastModifiedBy></cp:lastModifiedBy>" in core_xml
        assert "<dc:description></dc:description>" in core_xml
        assert "<dc:subject></dc:subject>" in core_xml
        assert "<cp:keywords></cp:keywords>" in core_xml
        assert f"<dc:title>{table.title}</dc:title>" in core_xml
        for part_name, xml_text in parts.items():
            for term in leak_terms:
                assert term not in xml_text, (part_name, term)
        assert "<Company/>" in app_xml
        assert "<Manager/>" in app_xml
        assert "<HyperlinkBase/>" in app_xml
