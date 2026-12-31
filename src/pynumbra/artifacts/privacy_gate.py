# SPDX-License-Identifier: Apache-2.0
"""Reusable fail-closed outbound privacy gate and small-cell disclosure suppressor.

Provides pure-stdlib contracts and auditors verifying that publication tables,
figures, reports, captions, axis labels, SVG files, and JSON/Markdown/CSV/LaTeX
artifacts are free of host filesystem paths, raw DICOM UIDs, ISO calendar dates,
contact/SSN patterns, raw PHI keys, and non-pseudonymous identifier leaks before
export. Never echoes raw offending values in violations, findings, or errors.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from pynumbra.core._privacy import (
    DEFAULT_ALLOWED_PSEUDONYM_PREFIXES,
    DEFAULT_PSEUDONYM_ID_KEYS,
    FORBIDDEN_PHI_KEYS_EXACT,
    FORBIDDEN_PHI_KEYS_LOWER,
    scan_string_for_leaks,
)
from pynumbra.core.findings import Finding, FindingSeverity
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "DEFAULT_ALLOWED_PSEUDONYM_PREFIXES",
    "DEFAULT_PSEUDONYM_ID_KEYS",
    "PRIVACY_GATE_SCHEMA",
    "PRIVACY_GATE_SCHEMA_VERSION",
    "PrivacyGateConfig",
    "PrivacyGateResult",
    "PrivacyViolation",
    "SmallCellSuppressionResult",
    "audit_export_privacy",
    "suppress_small_cells",
]

PRIVACY_GATE_SCHEMA = "pynumbra.privacy_gate"
PRIVACY_GATE_SCHEMA_VERSION = "0.1.0"

_TEXT_FILE_SUFFIXES: frozenset[str] = frozenset(
    {
        ".txt",
        ".md",
        ".csv",
        ".tsv",
        ".tex",
        ".json",
        ".svg",
        ".xml",
        ".html",
        ".yml",
        ".yaml",
        ".rst",
    }
)


def _validate_nonneg_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or type(value) is not int or value < 0:
        raise InputError(f"{name} must be a non-negative integer; got {value!r}.")
    return value


@dataclass(frozen=True, slots=True)
class PrivacyGateConfig:
    """Configuration for outbound privacy scanning and small-cell suppression.

    Parameters
    ----------
    small_cell_k : int, optional
        Minimum unmasked non-zero cell count. Counts satisfying ``0 < n < k``
        are masked as ``"<k"``. Set to ``0`` to disable suppression (for
        public synthetic benchmarks only). Defaults to ``5``.
    strict : bool, optional
        When ``True`` (default), :func:`audit_export_privacy` fails closed by
        raising :class:`~pynumbra.errors.ContractViolationError` on any hard
        leak violation.
    allowed_pseudonym_prefixes : tuple[str, ...], optional
        Allowed prefixes for identifier values checked under
        ``pseudonym_id_keys``. Defaults to ``DEFAULT_ALLOWED_PSEUDONYM_PREFIXES``.
    check_pseudonym_prefixes : bool, optional
        When ``True`` (default), validate values under ``pseudonym_id_keys``
        against ``allowed_pseudonym_prefixes``.
    pseudonym_id_keys : tuple[str, ...], optional
        Mapping keys whose string values (or lists of string values) are
        treated as personal identifiers and must match an allowed prefix.
    check_complementary_suppression : bool, optional
        When ``True`` (default), emit warnings for rows/columns with a visible
        marginal total where exactly one cell is suppressed.
    allow_host_paths : bool, optional
        When ``False`` (default), block host filesystem paths.
    check_dicom_uids : bool, optional
        When ``True`` (default), block raw DICOM UID prefixes.
    allow_iso_dates : bool, optional
        When ``False`` (default), block ISO calendar dates (``YYYY-MM-DD``).
    check_contact_info : bool, optional
        When ``True`` (default), block email, phone, SSN, and labeled MRN patterns.
    extra_forbidden_terms : tuple[str, ...], optional
        Additional case-insensitive literal terms to block on export.
    """

    small_cell_k: int = 5
    strict: bool = True
    allowed_pseudonym_prefixes: tuple[str, ...] = DEFAULT_ALLOWED_PSEUDONYM_PREFIXES
    check_pseudonym_prefixes: bool = True
    pseudonym_id_keys: tuple[str, ...] = DEFAULT_PSEUDONYM_ID_KEYS
    check_complementary_suppression: bool = True
    allow_host_paths: bool = False
    check_dicom_uids: bool = True
    allow_iso_dates: bool = False
    check_contact_info: bool = True
    extra_forbidden_terms: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate numeric thresholds and freeze tuple fields."""
        _validate_nonneg_int("PrivacyGateConfig.small_cell_k", self.small_cell_k)
        if type(self.strict) is not bool:
            raise InputError("PrivacyGateConfig.strict must be a boolean.")
        if type(self.check_pseudonym_prefixes) is not bool:
            raise InputError("PrivacyGateConfig.check_pseudonym_prefixes must be a boolean.")
        if type(self.check_complementary_suppression) is not bool:
            raise InputError("PrivacyGateConfig.check_complementary_suppression must be a boolean.")
        prefixes = tuple(self.allowed_pseudonym_prefixes)
        if self.check_pseudonym_prefixes and not prefixes:
            raise InputError(
                "PrivacyGateConfig.allowed_pseudonym_prefixes must be non-empty when "
                "check_pseudonym_prefixes is True."
            )
        for prefix in prefixes:
            if type(prefix) is not str or not prefix:
                raise InputError(
                    "PrivacyGateConfig.allowed_pseudonym_prefixes entries must be "
                    "non-empty strings."
                )
        object.__setattr__(self, "allowed_pseudonym_prefixes", prefixes)
        object.__setattr__(self, "pseudonym_id_keys", tuple(self.pseudonym_id_keys))
        object.__setattr__(
            self,
            "extra_forbidden_terms",
            tuple(term for term in self.extra_forbidden_terms if term),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize gate configuration to a strict RFC-8259 JSON dictionary."""
        return {
            "small_cell_k": self.small_cell_k,
            "strict": self.strict,
            "allowed_pseudonym_prefixes": list(self.allowed_pseudonym_prefixes),
            "check_pseudonym_prefixes": self.check_pseudonym_prefixes,
            "pseudonym_id_keys": list(self.pseudonym_id_keys),
            "check_complementary_suppression": self.check_complementary_suppression,
            "allow_host_paths": self.allow_host_paths,
            "check_dicom_uids": self.check_dicom_uids,
            "allow_iso_dates": self.allow_iso_dates,
            "check_contact_info": self.check_contact_info,
            "n_extra_forbidden_terms": len(self.extra_forbidden_terms),
        }


@dataclass(frozen=True, slots=True)
class PrivacyViolation:
    """Single redacted privacy-gate violation or disclosure warning.

    Parameters
    ----------
    code : str
        Static literal finding code (e.g., ``"privacy_host_path_detected"``).
    location : str
        Sanitized field path, table coordinate, or file basename.
    message : str
        Redacted human-readable description containing no raw sensitive values.
    severity : FindingSeverity, optional
        Severity level (default ``"error"``).
    count : int, optional
        Number of matches aggregated at ``location`` (default ``1``).
    hard : bool, optional
        When ``True`` (default), causes fail-closed rejection under ``strict=True``.
    """

    code: str
    location: str
    message: str
    severity: FindingSeverity = "error"
    count: int = 1
    hard: bool = True

    def __post_init__(self) -> None:
        """Validate static code, location, message, and count invariants."""
        if type(self.code) is not str or not self.code.strip():
            raise ContractViolationError("PrivacyViolation.code must be a non-empty string.")
        if type(self.location) is not str or not self.location.strip():
            raise ContractViolationError("PrivacyViolation.location must be a non-empty string.")
        if type(self.message) is not str or not self.message.strip():
            raise ContractViolationError("PrivacyViolation.message must be a non-empty string.")
        if isinstance(self.count, bool) or type(self.count) is not int or self.count < 1:
            raise ContractViolationError("PrivacyViolation.count must be a positive integer.")

    def to_finding(self) -> Finding:
        """Convert this violation into a structured :class:`Finding`."""
        return Finding(
            code=self.code,
            message=f"[{self.location}] {self.message} (count={self.count}).",
            severity=self.severity,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this violation to a strict RFC-8259 JSON dictionary."""
        return {
            "code": self.code,
            "location": self.location,
            "message": self.message,
            "severity": self.severity,
            "count": self.count,
            "hard": self.hard,
        }


@dataclass(frozen=True, slots=True)
class SmallCellSuppressionResult:
    """Result of primary and optional complementary small-cell suppression.

    Parameters
    ----------
    rows : tuple[tuple[str, ...], ...]
        Formatted table strings with cells ``0 < n < k`` replaced by ``"<k"``.
    masked_positions : tuple[tuple[int, int], ...]
        Sorted ``(row_idx, col_idx)`` coordinates masked by primary suppression.
    secondary_suppressed_positions : tuple[tuple[int, int], ...]
        Sorted ``(row_idx, col_idx)`` coordinates additionally masked when
        ``apply_complementary=True``.
    complementary_risk_rows : tuple[int, ...]
        Row indices with a visible row marginal where exactly one cell remains
        suppressed (enabling back-calculation by subtraction).
    complementary_risk_cols : tuple[int, ...]
        Column indices with a visible column marginal where exactly one cell
        remains suppressed.
    formatted_row_totals : tuple[str, ...] | None
        Formatted row totals (small totals masked as ``"<k"``) when supplied.
    formatted_col_totals : tuple[str, ...] | None
        Formatted column totals (small totals masked as ``"<k"``) when supplied.
    small_cell_k : int
        Suppression threshold applied (``0`` means disabled).
    n_primary_suppressed : int
        Count of cells masked by primary suppression.
    n_secondary_suppressed : int
        Count of cells masked by secondary complementary suppression.
    findings : tuple[Finding, ...]
        Structured findings summarizing suppression and complementary risks.
    """

    rows: tuple[tuple[str, ...], ...]
    masked_positions: tuple[tuple[int, int], ...]
    secondary_suppressed_positions: tuple[tuple[int, int], ...]
    complementary_risk_rows: tuple[int, ...]
    complementary_risk_cols: tuple[int, ...]
    formatted_row_totals: tuple[str, ...] | None
    formatted_col_totals: tuple[str, ...] | None
    small_cell_k: int
    n_primary_suppressed: int
    n_secondary_suppressed: int
    findings: tuple[Finding, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the suppression summary to a strict RFC-8259 JSON dictionary."""
        return {
            "small_cell_k": self.small_cell_k,
            "rows": [list(row) for row in self.rows],
            "masked_positions": [list(pos) for pos in self.masked_positions],
            "secondary_suppressed_positions": [
                list(pos) for pos in self.secondary_suppressed_positions
            ],
            "complementary_risk_rows": list(self.complementary_risk_rows),
            "complementary_risk_cols": list(self.complementary_risk_cols),
            "formatted_row_totals": (
                list(self.formatted_row_totals) if self.formatted_row_totals is not None else None
            ),
            "formatted_col_totals": (
                list(self.formatted_col_totals) if self.formatted_col_totals is not None else None
            ),
            "n_primary_suppressed": self.n_primary_suppressed,
            "n_secondary_suppressed": self.n_secondary_suppressed,
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _coerce_nonneg_int(val: Any, context: str) -> int:
    if isinstance(val, bool):
        raise InputError(f"{context} must be a non-negative integer, not bool.")
    if isinstance(val, int):
        if val < 0:
            raise InputError(f"{context} must be non-negative; got {val}.")
        return val
    # Handle NumPy integer scalars without importing numpy.
    item = getattr(val, "item", None)
    if callable(item):
        native = item()
        if isinstance(native, int) and not isinstance(native, bool) and native >= 0:
            return native
    raise InputError(f"{context} must be a non-negative integer; got {type(val).__name__}.")


def _find_complementary_risks(
    suppressed: list[list[bool]],
    n_rows: int,
    n_cols: int,
    *,
    check_rows: bool,
    check_cols: bool,
) -> tuple[list[int], list[int]]:
    risk_rows: list[int] = []
    if check_rows:
        for r in range(n_rows):
            if sum(suppressed[r]) == 1:
                risk_rows.append(r)
    risk_cols: list[int] = []
    if check_cols:
        for c in range(n_cols):
            if sum(suppressed[r][c] for r in range(n_rows)) == 1:
                risk_cols.append(c)
    return risk_rows, risk_cols


def suppress_small_cells(
    counts: Sequence[Sequence[Any]] | Any,
    *,
    small_cell_k: int = 5,
    row_totals: Sequence[Any] | None = None,
    col_totals: Sequence[Any] | None = None,
    has_visible_row_totals: bool = False,
    has_visible_col_totals: bool = False,
    row_labels: Sequence[str] | None = None,
    col_labels: Sequence[str] | None = None,
    apply_complementary: bool = False,
) -> SmallCellSuppressionResult:
    """Apply small-cell suppression (``0 < n < k -> "<k"``) and check marginal risks.

    Detects complementary suppression risks where a single suppressed cell in a
    row or column with a visible marginal total can be reconstructed by
    subtraction. When ``apply_complementary=True``, deterministically applies
    secondary suppression to the smallest remaining non-zero cell in each
    at-risk row or column.

    Parameters
    ----------
    counts : Sequence[Sequence[int]] | array_like
        Rectangular 2D matrix of non-negative integer cell counts.
    small_cell_k : int, optional
        Suppression threshold. Cells with ``0 < n < small_cell_k`` are masked
        as ``"<k"``. ``0`` disables suppression entirely. Defaults to ``5``.
    row_totals : Sequence[int] | None, optional
        Optional visible row marginal totals. Passing ``row_totals`` enables
        row-level complementary risk checks automatically.
    col_totals : Sequence[int] | None, optional
        Optional visible column marginal totals. Passing ``col_totals`` enables
        column-level complementary risk checks automatically.
    has_visible_row_totals : bool, optional
        Flag indicating visible row totals exist even when ``row_totals`` is
        omitted.
    has_visible_col_totals : bool, optional
        Flag indicating visible column totals exist even when ``col_totals`` is
        omitted.
    row_labels : Sequence[str] | None, optional
        Optional human-readable row labels used in diagnostic finding messages.
    col_labels : Sequence[str] | None, optional
        Optional human-readable column labels used in diagnostic finding messages.
    apply_complementary : bool, optional
        When ``True``, apply iterative deterministic secondary suppression to
        mitigate single-cell subtraction risks. Defaults to ``False``.

    Returns
    -------
    SmallCellSuppressionResult
        Formatted cell strings, masked coordinates, residual complementary risk
        indices, and structured :class:`Finding` diagnostics.
    """
    k = _validate_nonneg_int("small_cell_k", small_cell_k)

    raw_rows: list[list[Any]] = [list(row) for row in counts]
    if not raw_rows:
        raise InputError("counts must be a non-empty 2D matrix of non-negative integers.")
    n_rows = len(raw_rows)
    n_cols = len(raw_rows[0])
    if n_cols == 0:
        raise InputError("counts rows must be non-empty.")

    grid: list[list[int]] = []
    for r, raw_row in enumerate(raw_rows):
        if len(raw_row) != n_cols:
            raise InputError(
                f"counts must be rectangular; row {r} has {len(raw_row)} columns, "
                f"expected {n_cols}."
            )
        grid.append(
            [_coerce_nonneg_int(cell, f"counts[{r}][{c}]") for c, cell in enumerate(raw_row)]
        )

    parsed_row_totals: list[int] | None = None
    if row_totals is not None:
        raw_rt = list(row_totals)
        if len(raw_rt) != n_rows:
            raise InputError(
                f"row_totals length ({len(raw_rt)}) must match number of rows ({n_rows})."
            )
        parsed_row_totals = [
            _coerce_nonneg_int(val, f"row_totals[{r}]") for r, val in enumerate(raw_rt)
        ]

    parsed_col_totals: list[int] | None = None
    if col_totals is not None:
        raw_ct = list(col_totals)
        if len(raw_ct) != n_cols:
            raise InputError(
                f"col_totals length ({len(raw_ct)}) must match number of columns ({n_cols})."
            )
        parsed_col_totals = [
            _coerce_nonneg_int(val, f"col_totals[{c}]") for c, val in enumerate(raw_ct)
        ]

    if row_labels is not None and len(row_labels) != n_rows:
        raise InputError(
            f"row_labels length ({len(row_labels)}) must match number of rows ({n_rows})."
        )
    if col_labels is not None and len(col_labels) != n_cols:
        raise InputError(
            f"col_labels length ({len(col_labels)}) must match number of columns ({n_cols})."
        )

    if k == 0:
        return SmallCellSuppressionResult(
            rows=tuple(tuple(str(val) for val in row) for row in grid),
            masked_positions=(),
            secondary_suppressed_positions=(),
            complementary_risk_rows=(),
            complementary_risk_cols=(),
            formatted_row_totals=(
                tuple(str(v) for v in parsed_row_totals) if parsed_row_totals is not None else None
            ),
            formatted_col_totals=(
                tuple(str(v) for v in parsed_col_totals) if parsed_col_totals is not None else None
            ),
            small_cell_k=0,
            n_primary_suppressed=0,
            n_secondary_suppressed=0,
            findings=(),
        )

    suppressed: list[list[bool]] = [[False] * n_cols for _ in range(n_rows)]
    primary_positions: list[tuple[int, int]] = []
    for r in range(n_rows):
        for c in range(n_cols):
            val = grid[r][c]
            if 0 < val < k:
                suppressed[r][c] = True
                primary_positions.append((r, c))

    check_rows = (parsed_row_totals is not None) or has_visible_row_totals
    check_cols = (parsed_col_totals is not None) or has_visible_col_totals

    secondary_positions: list[tuple[int, int]] = []
    if apply_complementary and (check_rows or check_cols):
        # Iteratively suppress the smallest unsuppressed positive cell in any
        # marginal with exactly one suppressed cell.
        for _ in range(n_rows * n_cols):
            risk_rows, risk_cols = _find_complementary_risks(
                suppressed, n_rows, n_cols, check_rows=check_rows, check_cols=check_cols
            )
            if not risk_rows and not risk_cols:
                break
            changed = False
            for r in risk_rows:
                if sum(suppressed[r]) != 1:
                    continue
                candidates = [
                    (grid[r][c], c)
                    for c in range(n_cols)
                    if not suppressed[r][c] and grid[r][c] > 0
                ]
                if not candidates:
                    candidates = [(grid[r][c], c) for c in range(n_cols) if not suppressed[r][c]]
                if candidates:
                    _, chosen_c = min(candidates)
                    suppressed[r][chosen_c] = True
                    secondary_positions.append((r, chosen_c))
                    changed = True
            for c in risk_cols:
                if sum(suppressed[r][c] for r in range(n_rows)) != 1:
                    continue
                candidates = [
                    (grid[r][c], r)
                    for r in range(n_rows)
                    if not suppressed[r][c] and grid[r][c] > 0
                ]
                if not candidates:
                    candidates = [(grid[r][c], r) for r in range(n_rows) if not suppressed[r][c]]
                if candidates:
                    _, chosen_r = min(candidates)
                    suppressed[chosen_r][c] = True
                    secondary_positions.append((chosen_r, c))
                    changed = True
            if not changed:
                break

    risk_rows, risk_cols = _find_complementary_risks(
        suppressed, n_rows, n_cols, check_rows=check_rows, check_cols=check_cols
    )

    token = f"<{k}"
    formatted_rows = tuple(
        tuple(token if suppressed[r][c] else str(grid[r][c]) for c in range(n_cols))
        for r in range(n_rows)
    )
    fmt_row_totals = (
        tuple(token if 0 < v < k else str(v) for v in parsed_row_totals)
        if parsed_row_totals is not None
        else None
    )
    fmt_col_totals = (
        tuple(token if 0 < v < k else str(v) for v in parsed_col_totals)
        if parsed_col_totals is not None
        else None
    )

    findings: list[Finding] = []
    if primary_positions:
        findings.append(
            Finding(
                code="privacy_small_cell_suppressed",
                severity="info",
                message=(
                    f"Suppressed {len(primary_positions)} small cell(s) with 0 < n < {k} "
                    f"as '{token}' (secondary={len(secondary_positions)})."
                ),
            )
        )
    if risk_rows:
        labels = (
            ", ".join(row_labels[r] for r in risk_rows)
            if row_labels is not None
            else ", ".join(str(r) for r in risk_rows)
        )
        findings.append(
            Finding(
                code="privacy_complementary_suppression_risk",
                severity="warning",
                message=(
                    f"Row(s) [{labels}] contain a single suppressed cell with a visible "
                    "marginal total; back-calculation by subtraction may be possible."
                ),
            )
        )
    if risk_cols:
        labels = (
            ", ".join(col_labels[c] for c in risk_cols)
            if col_labels is not None
            else ", ".join(str(c) for c in risk_cols)
        )
        findings.append(
            Finding(
                code="privacy_complementary_suppression_risk",
                severity="warning",
                message=(
                    f"Column(s) [{labels}] contain a single suppressed cell with a visible "
                    "marginal total; back-calculation by subtraction may be possible."
                ),
            )
        )

    return SmallCellSuppressionResult(
        rows=formatted_rows,
        masked_positions=tuple(sorted(primary_positions)),
        secondary_suppressed_positions=tuple(sorted(set(secondary_positions))),
        complementary_risk_rows=tuple(risk_rows),
        complementary_risk_cols=tuple(risk_cols),
        formatted_row_totals=fmt_row_totals,
        formatted_col_totals=fmt_col_totals,
        small_cell_k=k,
        n_primary_suppressed=len(primary_positions),
        n_secondary_suppressed=len(set(secondary_positions)),
        findings=tuple(findings),
    )


@dataclass(frozen=True, slots=True)
class PrivacyGateResult:
    """Audit result returned by :func:`audit_export_privacy`.

    Parameters
    ----------
    passed : bool
        ``True`` if zero hard privacy violations were detected.
    strict : bool
        Effective strict mode flag used for the audit.
    small_cell_k : int
        Configured small-cell suppression threshold.
    violations : tuple[PrivacyViolation, ...]
        Redacted violations and warnings sorted deterministically.
    findings : tuple[Finding, ...]
        Structured findings emitted from violations and supplied disclosures.
    n_items_scanned : int
        Total count of strings, keys, table cells, and files inspected.
    n_hard_violations : int
        Total count of violations with ``hard=True``.
    n_warnings : int
        Total count of non-hard warning violations.
    suppressed_cells : int, optional
        Number of small cells reported as suppressed in audited tables.
    complementary_risk_count : int, optional
        Number of complementary suppression risk flags recorded.
    """

    passed: bool
    strict: bool
    small_cell_k: int
    violations: tuple[PrivacyViolation, ...]
    findings: tuple[Finding, ...]
    n_items_scanned: int
    n_hard_violations: int
    n_warnings: int
    suppressed_cells: int = 0
    complementary_risk_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize the privacy-gate report to strict RFC-8259 JSON values."""
        return {
            "schema": PRIVACY_GATE_SCHEMA,
            "schema_version": PRIVACY_GATE_SCHEMA_VERSION,
            "passed": self.passed,
            "strict": self.strict,
            "small_cell_k": self.small_cell_k,
            "n_items_scanned": self.n_items_scanned,
            "n_hard_violations": self.n_hard_violations,
            "n_warnings": self.n_warnings,
            "suppressed_cells": self.suppressed_cells,
            "complementary_risk_count": self.complementary_risk_count,
            "violations": [v.to_dict() for v in self.violations],
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self) -> str:
        """Serialize the privacy-gate report to canonical ASCII-safe JSON text."""
        return (
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                indent=2,
                ensure_ascii=True,
                allow_nan=False,
            )
            + "\n"
        )

    def to_markdown(self) -> str:
        """Render a deterministic redacted Markdown summary of the privacy gate."""
        status = "PASS" if self.passed else "FAIL"
        lines = [
            "# Outbound Privacy Gate Report",
            "",
            f"- **Status:** {status}",
            f"- **Strict Mode:** {'true' if self.strict else 'false'}",
            f"- **Small-Cell Threshold (k):** {self.small_cell_k}",
            f"- **Items Scanned:** {self.n_items_scanned}",
            f"- **Hard Violations:** {self.n_hard_violations}",
            f"- **Warnings:** {self.n_warnings}",
            f"- **Suppressed Cells:** {self.suppressed_cells}",
            f"- **Complementary Risk Flags:** {self.complementary_risk_count}",
            "",
        ]
        if self.violations:
            lines.extend(
                [
                    "## Violations and Warnings",
                    "",
                    "| Code | Severity | Hard | Location | Count | Message |",
                    "| --- | --- | --- | --- | --- | --- |",
                ]
            )
            for v in self.violations:
                loc = v.location.replace("|", "\\|").replace("\n", " ")
                msg = v.message.replace("|", "\\|").replace("\n", " ")
                lines.append(
                    f"| `{v.code}` | `{v.severity}` | {'yes' if v.hard else 'no'} "
                    f"| `{loc}` | {v.count} | {msg} |"
                )
            lines.append("")
        else:
            lines.extend(["No privacy violations or disclosure warnings detected.", ""])
        return "\n".join(lines)


def _is_pseudonymous(value: str, allowed_prefixes: tuple[str, ...]) -> bool:
    stripped = value.strip()
    if not stripped:
        return True
    return any(stripped.startswith(prefix) for prefix in allowed_prefixes)


def _scan_text_value(
    text: str,
    location: str,
    cfg: PrivacyGateConfig,
    violations: list[PrivacyViolation],
) -> None:
    for match in scan_string_for_leaks(
        text,
        allow_host_paths=cfg.allow_host_paths,
        check_dicom_uids=cfg.check_dicom_uids,
        allow_iso_dates=cfg.allow_iso_dates,
        check_contact_info=cfg.check_contact_info,
        extra_forbidden_terms=cfg.extra_forbidden_terms,
    ):
        violations.append(
            PrivacyViolation(
                code=match.code,
                location=location,
                message=match.message,
                severity="error",
                count=match.count,
                hard=True,
            )
        )


def _scan_nested(
    value: Any,
    location: str,
    cfg: PrivacyGateConfig,
    id_keys_lower: frozenset[str],
    violations: list[PrivacyViolation],
    *,
    in_id_key: bool = False,
) -> int:
    """Recursively scan nested payloads and return count of inspected items."""
    if value is None:
        return 1
    if isinstance(value, (bool, int, float)):
        if in_id_key and cfg.check_pseudonym_prefixes:
            violations.append(
                PrivacyViolation(
                    code="privacy_non_pseudonymous_id",
                    location=location,
                    message=(
                        "Non-string scalar value detected under identifier key (value redacted)."
                    ),
                    severity="error",
                    count=1,
                    hard=True,
                )
            )
        return 1
    if isinstance(value, str):
        _scan_text_value(value, location, cfg, violations)
        if (
            in_id_key
            and cfg.check_pseudonym_prefixes
            and value.strip()
            and not _is_pseudonymous(value, cfg.allowed_pseudonym_prefixes)
        ):
            violations.append(
                PrivacyViolation(
                    code="privacy_non_pseudonymous_id",
                    location=location,
                    message=(
                        "Identifier value does not match an allowed pseudonymous prefix "
                        "(value redacted)."
                    ),
                    severity="error",
                    count=1,
                    hard=True,
                )
            )
        return 1
    if isinstance(value, Mapping):
        scanned = 0
        mapping = cast(Mapping[Any, Any], value)
        for raw_key in sorted(mapping.keys(), key=str):
            key = str(raw_key)
            child_loc = f"{location}.{key}" if location else key
            _scan_text_value(key, f"{child_loc}:key", cfg, violations)
            scanned += 1
            if key in FORBIDDEN_PHI_KEYS_EXACT or key.lower() in FORBIDDEN_PHI_KEYS_LOWER:
                violations.append(
                    PrivacyViolation(
                        code="privacy_phi_key_detected",
                        location=child_loc,
                        message=(
                            "Forbidden raw PHI or DICOM identifier key detected (value redacted)."
                        ),
                        severity="error",
                        count=1,
                        hard=True,
                    )
                )
            child_in_id = key.lower() in id_keys_lower
            scanned += _scan_nested(
                mapping[raw_key],
                child_loc,
                cfg,
                id_keys_lower,
                violations,
                in_id_key=child_in_id,
            )
        return scanned
    if isinstance(value, (list, tuple)):
        scanned = 0
        for idx, item in enumerate(cast(Sequence[Any], value)):
            scanned += _scan_nested(
                item,
                f"{location}[{idx}]",
                cfg,
                id_keys_lower,
                violations,
                in_id_key=in_id_key,
            )
        return scanned
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return _scan_nested(
            to_dict(),
            location,
            cfg,
            id_keys_lower,
            violations,
            in_id_key=in_id_key,
        )
    _scan_text_value(str(value), location, cfg, violations)
    return 1


def audit_export_privacy(
    payload: Any = None,
    *,
    config: PrivacyGateConfig | None = None,
    strings: Mapping[str, str] | Sequence[str] | None = None,
    tables: Mapping[str, Sequence[Sequence[Any]]] | None = None,
    captions: Mapping[str, str] | Sequence[str] | None = None,
    axis_labels: Mapping[str, str] | Sequence[str] | None = None,
    paths: Mapping[str, str | Path] | Sequence[str | Path] | None = None,
    complementary_risks: Sequence[str] = (),
    suppressed_cell_count: int = 0,
    strict: bool | None = None,
) -> PrivacyGateResult:
    """Scan outbound artifacts for PHI, path, UID, date, contact, and ID leaks.

    Parameters
    ----------
    payload : Any, optional
        Optional string, nested JSON mapping/sequence, or contract object
        exposing ``.to_dict()``.
    config : PrivacyGateConfig | None, optional
        Privacy gate configuration (defaults to :class:`PrivacyGateConfig`).
    strings : Mapping[str, str] | Sequence[str] | None, optional
        Additional labeled or unlabeled strings to scan.
    tables : Mapping[str, Sequence[Sequence[Any]]] | None, optional
        Named 2D tabular grids (headers + rows) to scan cell by cell.
    captions : Mapping[str, str] | Sequence[str] | None, optional
        Figure/table caption text to scan.
    axis_labels : Mapping[str, str] | Sequence[str] | None, optional
        Figure titles, axis labels, and legend labels to scan.
    paths : Mapping[str, str | Path] | Sequence[str | Path] | None, optional
        Text or SVG files to read (UTF-8) and scan. Violation locations use
        sanitized labels or file basenames only (never parent host paths).
    complementary_risks : Sequence[str], optional
        Optional pre-detected complementary suppression risk descriptions.
    suppressed_cell_count : int, optional
        Optional count of suppressed small cells to record in the result.
    strict : bool | None, optional
        Override ``config.strict``. When ``True``, hard leak violations raise
        :class:`~pynumbra.errors.ContractViolationError`.

    Returns
    -------
    PrivacyGateResult
        Immutable redacted audit result.

    Raises
    ------
    ContractViolationError
        If effective ``strict`` is ``True`` and any hard leak violation occurs.
    InputError
        If a requested file path cannot be read as UTF-8 text.
    """
    cfg = config if config is not None else PrivacyGateConfig()
    effective_strict = cfg.strict if strict is None else bool(strict)
    _validate_nonneg_int("suppressed_cell_count", suppressed_cell_count)

    id_keys_lower = frozenset(k.lower() for k in cfg.pseudonym_id_keys)
    violations: list[PrivacyViolation] = []
    scanned = 0

    if payload is not None:
        scanned += _scan_nested(payload, "payload", cfg, id_keys_lower, violations)

    def _scan_text_group(group_name: str, group: Mapping[str, str] | Sequence[str] | None) -> int:
        if group is None:
            return 0
        count = 0
        if isinstance(group, Mapping):
            for key in sorted(group.keys(), key=str):
                count += _scan_nested(
                    group[key], f"{group_name}.{key}", cfg, id_keys_lower, violations
                )
        else:
            for idx, item in enumerate(group):
                count += _scan_nested(item, f"{group_name}[{idx}]", cfg, id_keys_lower, violations)
        return count

    scanned += _scan_text_group("strings", strings)
    scanned += _scan_text_group("captions", captions)
    scanned += _scan_text_group("axis_labels", axis_labels)

    if tables is not None:
        for table_name in sorted(tables.keys()):
            rows = tables[table_name]
            for r_idx, row in enumerate(rows):
                for c_idx, cell in enumerate(row):
                    scanned += _scan_nested(
                        cell,
                        f"tables.{table_name}[{r_idx},{c_idx}]",
                        cfg,
                        id_keys_lower,
                        violations,
                    )

    if paths is not None:
        path_items: list[tuple[str, Path]] = []
        if isinstance(paths, Mapping):
            for label in sorted(paths.keys(), key=str):
                path_items.append((str(label), Path(paths[label])))
        else:
            for raw_path in paths:
                p = Path(raw_path)
                path_items.append((f"file:{p.name}", p))

        for label, file_path in path_items:
            if not file_path.exists():
                raise InputError(f"Privacy gate input file does not exist: {label}.")
            if file_path.is_dir():
                raise InputError(f"Privacy gate input path is a directory: {label}.")
            if (
                file_path.suffix.lower() not in _TEXT_FILE_SUFFIXES
                and file_path.suffix.lower() != ""
            ):
                # Skip binary formats (e.g. PNG/PDF); metadata stripping is verified separately.
                scanned += 1
                continue
            try:
                content = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError as exc:
                raise InputError(f"Privacy gate input {label} is not valid UTF-8 text.") from exc
            except OSError as exc:
                detail = exc.strerror or type(exc).__name__
                raise InputError(f"Could not read privacy gate input {label}: {detail}.") from exc
            _scan_text_value(content, label, cfg, violations)
            scanned += 1

    risk_list = tuple(str(r) for r in complementary_risks if str(r).strip())
    if cfg.check_complementary_suppression:
        for idx, _risk in enumerate(risk_list):
            violations.append(
                PrivacyViolation(
                    code="privacy_complementary_suppression_risk",
                    location=f"complementary_risk[{idx}]",
                    message=(
                        "Single suppressed cell with visible marginal total may permit "
                        "back-calculation by subtraction."
                    ),
                    severity="warning",
                    count=1,
                    hard=False,
                )
            )

    violations_sorted = tuple(
        sorted(
            violations,
            key=lambda v: (0 if v.hard else 1, v.severity, v.code, v.location, v.message),
        )
    )
    findings = tuple(v.to_finding() for v in violations_sorted)
    n_hard = sum(1 for v in violations_sorted if v.hard)
    n_warn = sum(1 for v in violations_sorted if not v.hard)

    result = PrivacyGateResult(
        passed=(n_hard == 0),
        strict=effective_strict,
        small_cell_k=cfg.small_cell_k,
        violations=violations_sorted,
        findings=findings,
        n_items_scanned=scanned,
        n_hard_violations=n_hard,
        n_warnings=n_warn,
        suppressed_cells=suppressed_cell_count,
        complementary_risk_count=len(risk_list),
    )

    if effective_strict and not result.passed:
        codes = ", ".join(sorted({v.code for v in violations_sorted if v.hard}))
        raise ContractViolationError(
            f"Outbound privacy gate blocked export: {n_hard} hard violation(s) "
            f"detected [{codes}]. Resolve or redact flagged locations before publishing."
        )
    return result
