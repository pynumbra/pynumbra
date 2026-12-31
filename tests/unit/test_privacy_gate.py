# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from pynumbra.artifacts.privacy_gate import (
    DEFAULT_ALLOWED_PSEUDONYM_PREFIXES,
    PrivacyGateConfig,
    PrivacyViolation,
    audit_export_privacy,
    suppress_small_cells,
)
from pynumbra.errors import ContractViolationError, InputError


def test_privacy_gate_config_validation_and_dict() -> None:
    cfg = PrivacyGateConfig(small_cell_k=5, strict=True, extra_forbidden_terms=("SECRET_TOKEN", ""))
    data = cfg.to_dict()
    assert data["small_cell_k"] == 5
    assert data["strict"] is True
    assert data["n_extra_forbidden_terms"] == 1
    assert "SECRET_TOKEN" not in json.dumps(data)
    assert list(DEFAULT_ALLOWED_PSEUDONYM_PREFIXES) == data["allowed_pseudonym_prefixes"]

    with pytest.raises(InputError, match="non-negative"):
        PrivacyGateConfig(small_cell_k=-1)
    with pytest.raises(InputError, match="non-negative"):
        PrivacyGateConfig(small_cell_k=True)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="boolean"):
        PrivacyGateConfig(strict="yes")  # type: ignore[arg-type]
    with pytest.raises(InputError, match="boolean"):
        PrivacyGateConfig(check_pseudonym_prefixes=1)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="boolean"):
        PrivacyGateConfig(check_complementary_suppression=0)  # type: ignore[arg-type]
    with pytest.raises(InputError, match="non-empty"):
        PrivacyGateConfig(allowed_pseudonym_prefixes=())
    with pytest.raises(InputError, match="non-empty strings"):
        PrivacyGateConfig(allowed_pseudonym_prefixes=("PAT_", ""))


def test_privacy_violation_validation() -> None:
    v = PrivacyViolation(code="privacy_host_path_detected", location="x", message="redacted")
    assert v.to_finding().code == "privacy_host_path_detected"
    assert v.to_dict()["hard"] is True

    with pytest.raises(ContractViolationError):
        PrivacyViolation(code="", location="x", message="m")
    with pytest.raises(ContractViolationError):
        PrivacyViolation(code="c", location="", message="m")
    with pytest.raises(ContractViolationError):
        PrivacyViolation(code="c", location="x", message="")
    with pytest.raises(ContractViolationError):
        PrivacyViolation(code="c", location="x", message="m", count=0)


def test_suppress_small_cells_primary_and_complementary_math() -> None:
    # Cell (0,0)=2 is masked (<5); cell (1,0)=0 is NOT masked.
    # Row 0 has single suppressed cell with visible row total -> complementary risk.
    # Col 0 has single suppressed cell with visible col total -> complementary risk.
    counts = [[2, 10], [0, 12]]
    res = suppress_small_cells(
        counts,
        small_cell_k=5,
        row_totals=[12, 12],
        col_totals=[2, 22],
        row_labels=["GroupA", "GroupB"],
        col_labels=["SiteA", "SiteB"],
    )
    assert res.rows == (("<5", "10"), ("0", "12"))
    assert res.masked_positions == ((0, 0),)
    assert res.n_primary_suppressed == 1
    assert res.complementary_risk_rows == (0,)
    assert res.complementary_risk_cols == (0,)
    assert res.formatted_row_totals == ("12", "12")
    assert res.formatted_col_totals == ("<5", "22")
    codes = {f.code for f in res.findings}
    assert "privacy_small_cell_suppressed" in codes
    assert "privacy_complementary_suppression_risk" in codes
    serialized = json.dumps(res.to_dict(), allow_nan=False)
    assert '"n_primary_suppressed": 1' in serialized

    # Two suppressed cells in same row/col eliminate complementary risk.
    res_safe = suppress_small_cells(
        [[2, 3], [4, 1]],
        small_cell_k=5,
        row_totals=[5, 5],
        col_totals=[6, 4],
    )
    assert res_safe.complementary_risk_rows == ()
    assert res_safe.complementary_risk_cols == ()

    # apply_complementary=True suppresses smallest non-zero cell in at-risk row & col.
    res_auto = suppress_small_cells(
        np.array([[2, 10, 15], [8, 12, 20]], dtype=np.int64),
        small_cell_k=5,
        row_totals=[27, 40],
        col_totals=[10, 22, 35],
        apply_complementary=True,
    )
    assert res_auto.complementary_risk_rows == ()
    assert res_auto.complementary_risk_cols == ()
    assert res_auto.n_secondary_suppressed >= 2
    assert res_auto.rows[0][1] == "<5"
    assert res_auto.rows[1][0] == "<5"


def test_suppress_small_cells_disabled_and_validation() -> None:
    res = suppress_small_cells([[1, 2], [3, 4]], small_cell_k=0, row_totals=[3, 7])
    assert res.rows == (("1", "2"), ("3", "4"))
    assert res.n_primary_suppressed == 0
    assert res.findings == ()

    with pytest.raises(InputError, match="non-empty 2D"):
        suppress_small_cells([])
    with pytest.raises(InputError, match="non-empty"):
        suppress_small_cells([[]])
    with pytest.raises(InputError, match="rectangular"):
        suppress_small_cells([[1, 2], [3]])
    with pytest.raises(InputError, match="non-negative"):
        suppress_small_cells([[-1, 2]])
    with pytest.raises(InputError, match="not bool"):
        suppress_small_cells([[True, 2]])
    with pytest.raises(InputError, match="non-negative integer"):
        suppress_small_cells([["bad", 2]])
    with pytest.raises(InputError, match="row_totals"):
        suppress_small_cells([[1, 2]], row_totals=[1, 2])
    with pytest.raises(InputError, match="col_totals"):
        suppress_small_cells([[1, 2]], col_totals=[1])
    with pytest.raises(InputError, match="row_labels"):
        suppress_small_cells([[1, 2]], row_labels=["a", "b"])
    with pytest.raises(InputError, match="col_labels"):
        suppress_small_cells([[1, 2]], col_labels=["x"])


@pytest.mark.parametrize(
    ("secret", "expected_code"),
    [
        ("/Users/alice/private/data.csv", "privacy_host_path_detected"),
        ("/home/bob/study/out", "privacy_host_path_detected"),
        (r"C:\Users\carol\records\file.txt", "privacy_host_path_detected"),
        ("1.2.840.113619.2.55.3.604688119", "privacy_dicom_uid_detected"),
        ("2.25.1234567890123456789012345", "privacy_dicom_uid_detected"),
        ("Scanned on 2024-07-19", "privacy_iso_date_detected"),
        ("Contact researcher@example.org", "privacy_email_detected"),
        ("Call 555-234-5678 for details", "privacy_phone_detected"),
        ("Record 123-45-6789 redacted", "privacy_ssn_detected"),
        ("MRN: A1234567", "privacy_non_pseudonymous_id"),
    ],
)
def test_audit_export_privacy_blocks_leaks_without_echoing_secret(
    secret: str, expected_code: str
) -> None:
    with pytest.raises(ContractViolationError) as exc_info:
        audit_export_privacy({"note": secret}, strict=True)
    msg = str(exc_info.value)
    assert expected_code in msg
    assert secret not in msg

    # Non-strict mode returns structured report, JSON, and Markdown without raw secret.
    res = audit_export_privacy({"note": secret}, strict=False)
    assert res.passed is False
    assert res.n_hard_violations >= 1
    assert expected_code in {v.code for v in res.violations}
    assert secret not in res.to_json()
    assert secret not in res.to_markdown()
    parsed = json.loads(res.to_json())
    assert parsed["passed"] is False


def test_audit_export_privacy_pseudonyms_phi_keys_files_and_warnings(tmp_path: Path) -> None:
    # Allowed pseudonymous prefixes pass cleanly.
    ok = audit_export_privacy(
        {
            "patient_id": "PAT_0001",
            "case_id": "CASE_42",
            "site_id": "SITE_ALPHA",
            "score": 0.912,
            "missing": float("nan"),
            "flag": True,
            "empty": None,
        },
        strings={"note": "Aggregate model evaluation summary."},
        tables={"t1": [["Metric", "Value"], ["AUROC", "0.912"]]},
        captions=["Table 1 summary"],
        axis_labels=["Threshold Probability"],
        complementary_risks=["Row 0 single suppressed cell"],
        suppressed_cell_count=2,
        strict=True,
    )
    assert ok.passed is True
    assert ok.n_hard_violations == 0
    assert ok.n_warnings == 1
    assert ok.suppressed_cells == 2
    assert ok.complementary_risk_count == 1
    assert "PASS" in ok.to_markdown()

    # Non-pseudonymous identifier under patient_id is blocked.
    with pytest.raises(ContractViolationError, match="privacy_non_pseudonymous_id"):
        audit_export_privacy({"patient_id": "JohnSmith_99"}, strict=True)

    # CA-006: non-string scalar IDs under pseudonym_id_keys are blocked without echoing value.
    for bad_id in (9876543, 123.45, True):
        with pytest.raises(ContractViolationError, match="privacy_non_pseudonymous_id") as exc_num:
            audit_export_privacy({"patient_id": bad_id}, strict=True)
        assert str(bad_id) not in str(exc_num.value)
    with pytest.raises(ContractViolationError, match="privacy_non_pseudonymous_id") as exc_list:
        audit_export_privacy({"case_id": [1001, 1002]}, strict=True)
    assert "1001" not in str(exc_list.value)
    assert "1002" not in str(exc_list.value)

    # Raw DICOM PHI key is blocked without echoing value.
    with pytest.raises(ContractViolationError, match="privacy_phi_key_detected") as exc_phi:
        audit_export_privacy({"PatientID": "PAT_0001"}, strict=True)
    assert "PAT_0001" not in str(exc_phi.value)

    # Extra forbidden term is blocked.
    cfg = PrivacyGateConfig(extra_forbidden_terms=("forbidden_phrase",), strict=False)
    res_term = audit_export_privacy("contains FORBIDDEN_PHRASE here", config=cfg)
    assert "privacy_forbidden_term_detected" in {v.code for v in res_term.violations}

    # Text/SVG file scanning catches embedded host path without leaking parent path.
    svg = tmp_path / "leaky.svg"
    svg.write_text("<svg><desc>/Users/secretuser/work/fig.py</desc></svg>", encoding="utf-8")
    res_svg = audit_export_privacy(paths=[svg], strict=False)
    assert res_svg.passed is False
    assert "privacy_host_path_detected" in {v.code for v in res_svg.violations}
    assert str(tmp_path) not in res_svg.to_json()

    # Clean file + binary file pass.
    clean_txt = tmp_path / "clean.txt"
    clean_txt.write_text("Clean synthetic report.\n", encoding="utf-8")
    bin_file = tmp_path / "fig.png"
    bin_file.write_bytes(b"\x89PNG\r\n\x1a\n")
    res_files = audit_export_privacy(paths={"clean": clean_txt, "png": bin_file}, strict=True)
    assert res_files.passed is True

    # Missing, directory, and invalid UTF-8 paths fail loudly with InputError.
    with pytest.raises(InputError, match="does not exist"):
        audit_export_privacy(paths=[tmp_path / "missing.txt"])
    with pytest.raises(InputError, match="directory"):
        audit_export_privacy(paths=[tmp_path])
    bad_utf8 = tmp_path / "bad.txt"
    bad_utf8.write_bytes(b"\xff\xfe\x00\x01")
    with pytest.raises(InputError, match="UTF-8"):
        audit_export_privacy(paths=[bad_utf8])

    # Contract object exposing to_dict() works seamlessly.
    class _Obj:
        def to_dict(self) -> dict[str, object]:
            return {"case_id": "CASE_01", "items": [1, 2, 3]}

    assert audit_export_privacy(_Obj(), strict=True).passed is True

    # Ensure current user path check does not leak os.path.expanduser("~").
    home_dir = os.path.expanduser("~")
    if home_dir.startswith(("/Users/", "/home/")):
        with pytest.raises(ContractViolationError) as exc_home:
            audit_export_privacy(f"saved to {home_dir}/out.csv", strict=True)
        assert home_dir not in str(exc_home.value)
