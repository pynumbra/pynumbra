# SPDX-License-Identifier: Apache-2.0
"""Deterministic publication-ready Table 1 and Table 2 exporters.

Generates cohort balance summaries (Table 1) and model/external-validation
evaluation summaries (Table 2) with automatic small-cell suppression and
deterministic CSV, Markdown, LaTeX ``booktabs``, and optional lazy DOCX export.
Zero top-level optional dependencies; ``python-docx`` is imported lazily only
when writing ``.docx`` files.
"""

from __future__ import annotations

import csv
import importlib
import io
import math
import os
import re
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from pynumbra.artifacts.privacy_gate import suppress_small_cells
from pynumbra.core.findings import Finding
from pynumbra.core.identity import validate_identifier
from pynumbra.errors import ContractViolationError, InputError, UnsupportedInputError

__all__ = [
    "PUBLICATION_TABLE_SCHEMA",
    "PUBLICATION_TABLE_SCHEMA_VERSION",
    "ContinuousFormat",
    "PublicationTable",
    "TableFormat",
    "build_table1_cohort_summary",
    "build_table2_evaluation_summary",
    "escape_latex",
    "export_publication_table",
    "export_table_docx",
]

PUBLICATION_TABLE_SCHEMA = "pynumbra.publication_table"
PUBLICATION_TABLE_SCHEMA_VERSION = "0.1.0"

ContinuousFormat = Literal["median_iqr", "mean_sd", "both"]
TableFormat = Literal["csv", "md", "tex", "docx"]

_VALID_TABLE_FORMATS: frozenset[str] = frozenset({"csv", "md", "tex", "docx"})
_VALID_CONTINUOUS_FORMATS: frozenset[str] = frozenset({"median_iqr", "mean_sd", "both"})
_LATEX_LABEL_RE = re.compile(r"^[A-Za-z0-9._:-]+$")

_LATEX_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("\\", r"\textbackslash{}"),
    ("&", r"\&"),
    ("%", r"\%"),
    ("$", r"\$"),
    ("#", r"\#"),
    ("_", r"\_"),
    ("{", r"\{"),
    ("}", r"\}"),
    ("~", r"\textasciitilde{}"),
    ("^", r"\textasciicircum{}"),
)


def escape_latex(text: str) -> str:
    r"""Escape LaTeX special characters deterministically without double-escaping.

    Replaces ``\\``, ``&``, ``%``, ``$``, ``#``, ``_``, ``{``, ``}``, ``~``,
    and ``^`` in a single pass.
    """
    if not text:
        return ""
    repl_map = dict(_LATEX_REPLACEMENTS)
    return "".join(repl_map.get(ch, ch) for ch in text)


def _csv_text(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    for row in rows:
        writer.writerow(row)
    return buf.getvalue()


def _md_cell(text: str) -> str:
    return text.replace("\r\n", " ").replace("\n", " ").replace("|", "\\|")


def _write_text_atomic(payload: str, path: str | Path, *, overwrite: bool = False) -> Path:
    target = Path(path)
    if target.exists():
        if target.is_dir():
            raise InputError(f"Table output destination is a directory: {target}")
        if not overwrite:
            raise InputError(f"Table output file already exists (pass overwrite=True): {target}")

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def _validate_small_cell_k(small_cell_k: int) -> int:
    if isinstance(small_cell_k, bool) or type(small_cell_k) is not int or small_cell_k < 0:
        raise InputError(f"small_cell_k must be a non-negative integer; got {small_cell_k!r}.")
    return small_cell_k


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return math.isfinite(float(cast(int | float | np.integer[Any] | np.floating[Any], value)))
    return False


def _to_float_or_none(value: Any) -> float | None:
    if _is_finite_number(value):
        return float(value)
    return None


def _fmt_count(n: int, small_cell_k: int) -> str:
    if small_cell_k > 0 and 0 < n < small_cell_k:
        return f"<{small_cell_k}"
    return str(n)


def _fmt_count_pct(n: int, denom: int, small_cell_k: int, *, decimals: int = 1) -> str:
    if small_cell_k > 0 and 0 < n < small_cell_k:
        return f"<{small_cell_k}"
    if denom <= 0:
        return f"{n} (N/A)"
    pct = 100.0 * float(n) / float(denom)
    return f"{n} ({pct:.{decimals}f}%)"


def _fmt_point_ci(
    value: Any,
    ci_low: Any = None,
    ci_high: Any = None,
    *,
    decimals: int = 3,
) -> str:
    v = _to_float_or_none(value)
    if v is None:
        return "N/A"
    lo = _to_float_or_none(ci_low)
    hi = _to_float_or_none(ci_high)
    if lo is not None and hi is not None:
        return f"{v:.{decimals}f} ({lo:.{decimals}f}-{hi:.{decimals}f})"
    return f"{v:.{decimals}f}"


def _fmt_continuous(
    values: np.ndarray,
    *,
    fmt: ContinuousFormat,
    decimals: int = 2,
) -> str:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "N/A"
    med = float(np.median(finite))
    q25 = float(np.percentile(finite, 25.0))
    q75 = float(np.percentile(finite, 75.0))
    mean = float(np.mean(finite))
    std = float(np.std(finite, ddof=0))
    if fmt == "median_iqr":
        return f"{med:.{decimals}f} [{q25:.{decimals}f}-{q75:.{decimals}f}]"
    if fmt == "mean_sd":
        return f"{mean:.{decimals}f} ({std:.{decimals}f})"
    return (
        f"{med:.{decimals}f} [{q25:.{decimals}f}-{q75:.{decimals}f}]; "
        f"{mean:.{decimals}f} ({std:.{decimals}f})"
    )


def _max_pairwise_smd(site_arrays: Mapping[str, np.ndarray]) -> float | None:
    """Compute maximum absolute pairwise SMD using pooled population SD (ddof=0)."""
    sites = sorted(site_arrays)
    max_smd: float | None = None
    for i in range(len(sites)):
        a = site_arrays[sites[i]]
        fa = a[np.isfinite(a)]
        if fa.size == 0:
            continue
        ma = float(np.mean(fa))
        sa = float(np.std(fa, ddof=0))
        for j in range(i + 1, len(sites)):
            b = site_arrays[sites[j]]
            fb = b[np.isfinite(b)]
            if fb.size == 0:
                continue
            mb = float(np.mean(fb))
            sb = float(np.std(fb, ddof=0))
            pooled_var = 0.5 * (sa * sa + sb * sb)
            if pooled_var <= 0.0:
                smd = 0.0 if ma == mb else None
            else:
                smd = abs(ma - mb) / math.sqrt(pooled_var)
            if smd is not None and (max_smd is None or smd > max_smd):
                max_smd = smd
    return max_smd


@dataclass(frozen=True, slots=True)
class PublicationTable:
    """Immutable, deterministic publication table with multi-format exporters.

    Parameters
    ----------
    table_id : str
        Pseudonymous identifier matching ``^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$``.
    title : str
        Human-readable table title.
    headers : tuple[str, ...]
        Non-empty column headers.
    rows : tuple[tuple[str, ...], ...]
        Table body rows, each matching ``len(headers)``.
    footnotes : tuple[str, ...], optional
        Provenance, statistical, and suppression footnotes.
    caption : str, optional
        Optional caption text for Markdown/LaTeX/DOCX output.
    small_cell_k : int, optional
        Small-cell suppression threshold applied when building this table.
    findings : tuple[Finding, ...], optional
        Diagnostic findings (including suppression and complementary risk flags).
    """

    table_id: str
    title: str
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    footnotes: tuple[str, ...] = ()
    caption: str = ""
    small_cell_k: int = 5
    findings: tuple[Finding, ...] = ()
    suppressed_cell_count: int = 0

    def __post_init__(self) -> None:
        """Validate identifier, header width, row rectangularity, and tuple immutability."""
        validate_identifier("table_id", self.table_id)
        if type(self.title) is not str or not self.title.strip():
            raise ContractViolationError("PublicationTable.title must be a non-empty string.")
        headers = tuple(str(h) for h in self.headers)
        if not headers:
            raise ContractViolationError("PublicationTable.headers must be non-empty.")
        norm_rows: list[tuple[str, ...]] = []
        for idx, row in enumerate(self.rows):
            norm_row = tuple(str(cell) for cell in row)
            if len(norm_row) != len(headers):
                raise ContractViolationError(
                    f"PublicationTable row {idx} has {len(norm_row)} cells, "
                    f"expected {len(headers)}."
                )
            norm_rows.append(norm_row)
        _validate_small_cell_k(self.small_cell_k)
        _validate_small_cell_k(self.suppressed_cell_count)
        object.__setattr__(self, "headers", headers)
        object.__setattr__(self, "rows", tuple(norm_rows))
        object.__setattr__(self, "footnotes", tuple(str(fn) for fn in self.footnotes))
        object.__setattr__(self, "findings", tuple(self.findings))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the table to a strict RFC-8259 JSON-compatible dictionary."""
        return {
            "schema": PUBLICATION_TABLE_SCHEMA,
            "schema_version": PUBLICATION_TABLE_SCHEMA_VERSION,
            "table_id": self.table_id,
            "title": self.title,
            "caption": self.caption,
            "headers": list(self.headers),
            "rows": [list(row) for row in self.rows],
            "footnotes": list(self.footnotes),
            "small_cell_k": self.small_cell_k,
            "suppressed_cell_count": self.suppressed_cell_count,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_csv(self) -> str:
        """Render the table as deterministic RFC-4180 CSV with LF endings."""
        return _csv_text(self.headers, self.rows)

    def to_markdown(self) -> str:
        """Render the table as deterministic Markdown with title, caption, and footnotes."""
        lines = [f"### {_md_cell(self.title)}", ""]
        if self.caption:
            lines.extend([self.caption.strip(), ""])
        lines.append("| " + " | ".join(_md_cell(h) for h in self.headers) + " |")
        lines.append("| " + " | ".join("---" for _ in self.headers) + " |")
        for row in self.rows:
            lines.append("| " + " | ".join(_md_cell(cell) for cell in row) + " |")
        if self.footnotes:
            lines.append("")
            for note in self.footnotes:
                lines.append(f"_{note}_")
        lines.append("")
        return "\n".join(lines)

    def to_latex(
        self,
        *,
        label: str | None = None,
        column_spec: str | None = None,
    ) -> str:
        r"""Render the table as clean LaTeX ``booktabs`` with full special-char escaping.

        Parameters
        ----------
        label : str | None, optional
            Optional LaTeX ``\\label{...}`` identifier (defaults to ``tab:<table_id>``).
        column_spec : str | None, optional
            Optional tabular column alignment specification (defaults to left-aligned
            first column and right-aligned numeric/summary columns).
        """
        n_cols = len(self.headers)
        col_spec = column_spec or ("l" + "r" * (n_cols - 1))
        cap_text = escape_latex(self.caption if self.caption else self.title)
        lbl = label if label is not None else f"tab:{self.table_id}"
        if not _LATEX_LABEL_RE.match(lbl):
            raise ContractViolationError(
                f"LaTeX label {lbl!r} must match ^[A-Za-z0-9._:-]+$ without special characters."
            )

        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{cap_text}}}",
            rf"\label{{{lbl}}}",
            rf"\begin{{tabular}}{{{col_spec}}}",
            r"\toprule",
            " & ".join(escape_latex(h) for h in self.headers) + r" \\",
            r"\midrule",
        ]
        for row in self.rows:
            lines.append(" & ".join(escape_latex(cell) for cell in row) + r" \\")
        lines.append(r"\bottomrule")
        lines.append(r"\end{tabular}")
        if self.footnotes:
            lines.append(r"\par\smallskip")
            joined = " ".join(escape_latex(note) for note in self.footnotes)
            lines.append(rf"\footnotesize {joined}")
        lines.append(r"\end{table}")
        lines.append("")
        return "\n".join(lines)

    def write_docx(self, path: str | Path, *, overwrite: bool = False) -> Path:
        """Export the table as a metadata-stripped ``.docx`` file (lazy ``python-docx``)."""
        return export_table_docx(self, path, overwrite=overwrite)


def export_table_docx(
    table: PublicationTable,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a :class:`PublicationTable` to DOCX using lazy ``python-docx``.

    Strips author/creator/comment core metadata fields so exported documents do
    not leak host or user identifiers.

    Raises
    ------
    UnsupportedInputError
        If optional dependency ``python-docx`` (module ``docx``) is not installed.
    """
    try:
        docx_mod = importlib.import_module("docx")
    except ImportError as exc:
        raise UnsupportedInputError(
            "DOCX table export requires the optional 'python-docx' package. "
            'Install it with `pip install "pynumbra[publish]"`.'
        ) from exc

    target = Path(path)
    if target.exists():
        if target.is_dir():
            raise InputError(f"DOCX output destination is a directory: {target}")
        if not overwrite:
            raise InputError(f"DOCX output file already exists (pass overwrite=True): {target}")

    doc = docx_mod.Document()
    props = doc.core_properties
    props.author = ""
    props.last_modified_by = ""
    props.title = table.title
    props.subject = ""
    props.comments = ""
    props.keywords = ""

    doc.add_heading(table.title, level=2)
    if table.caption:
        doc.add_paragraph(table.caption)

    w_table = doc.add_table(rows=1 + len(table.rows), cols=len(table.headers))
    for c_idx, header in enumerate(table.headers):
        w_table.rows[0].cells[c_idx].text = header
    for r_idx, row in enumerate(table.rows):
        for c_idx, cell in enumerate(row):
            w_table.rows[r_idx + 1].cells[c_idx].text = cell

    for note in table.footnotes:
        doc.add_paragraph(note)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp.docx",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
        doc.save(str(tmp_path))
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target


def export_publication_table(
    table: PublicationTable,
    output_dir: str | Path,
    *,
    stem: str | None = None,
    formats: Sequence[str] = ("csv", "md", "tex"),
    overwrite: bool = False,
) -> dict[str, Path]:
    """Atomically export a :class:`PublicationTable` in the requested formats.

    Returns a mapping from format name (``"csv"``, ``"md"``, ``"tex"``,
    ``"docx"``) to written destination path.
    """
    out_dir = Path(output_dir)
    if out_dir.exists() and not out_dir.is_dir():
        raise InputError(f"Table output directory path is not a directory: {out_dir}")

    norm_formats = tuple(fmt.strip().lower() for fmt in formats)
    if not norm_formats:
        raise InputError("formats must contain at least one format ('csv', 'md', 'tex', 'docx').")
    for fmt in norm_formats:
        if fmt not in _VALID_TABLE_FORMATS:
            raise InputError(
                f"Unsupported table format {fmt!r}; expected one of {sorted(_VALID_TABLE_FORMATS)}."
            )

    file_stem = stem if stem is not None else table.table_id
    validate_identifier("stem", file_stem)

    # Pre-check destinations before writing any file.
    for fmt in norm_formats:
        dest = out_dir / f"{file_stem}.{fmt}"
        if dest.exists():
            if dest.is_dir():
                raise InputError(f"Table output destination is a directory: {dest}")
            if not overwrite:
                raise InputError(f"Table output file already exists (pass overwrite=True): {dest}")

    written: dict[str, Path] = {}
    for fmt in norm_formats:
        dest = out_dir / f"{file_stem}.{fmt}"
        if fmt == "csv":
            written[fmt] = _write_text_atomic(table.to_csv(), dest, overwrite=overwrite)
        elif fmt == "md":
            written[fmt] = _write_text_atomic(table.to_markdown(), dest, overwrite=overwrite)
        elif fmt == "tex":
            written[fmt] = _write_text_atomic(table.to_latex(), dest, overwrite=overwrite)
        else:
            written[fmt] = export_table_docx(table, dest, overwrite=overwrite)
    return written


def _extract_cohort_audit_table1(
    audit_map: Mapping[str, Any],
    *,
    continuous_format: ContinuousFormat,
    small_cell_k: int,
    include_missingness: bool,
    include_smd: bool,
    title: str,
    table_id: str,
    decimals: int,
) -> PublicationTable:
    sites = sorted(str(s) for s in cast(Sequence[Any], audit_map.get("sites", ())))
    n_rows = int(audit_map.get("n_rows", 0))
    n_patients = int(audit_map.get("n_unique_patients", n_rows))
    site_class_counts = cast(
        Mapping[str, Mapping[str, Any]], audit_map.get("site_class_counts", {})
    )
    if not sites and site_class_counts:
        sites = sorted(str(s) for s in site_class_counts)
    stratified = len(sites) >= 2

    headers: list[str] = ["Characteristic", "Overall"]
    if stratified:
        headers.extend(sites)
        if include_smd:
            headers.append("Max |SMD|")

    rows: list[tuple[str, ...]] = []
    findings: list[Finding] = []
    suppressed_total = 0
    pct_omitted = False

    def _pad(row: list[str]) -> tuple[str, ...]:
        while len(row) < len(headers):
            row.append("")
        return tuple(row)

    # Infer per-site sample counts when available (used for Samples row and missingness counts).
    site_n_map: dict[str, int] = {}
    if site_class_counts:
        for s in sites:
            s_counts = site_class_counts.get(s)
            if s_counts:
                site_n_map[s] = sum(int(v) for v in s_counts.values())

    cov_shift = cast(Mapping[str, Mapping[str, Any]], audit_map.get("numeric_covariate_shift", {}))
    site_miss_raw = cast(Mapping[str, Mapping[str, Any]], audit_map.get("site_missingness", {}))
    for s in sites:
        if s in site_n_map:
            continue
        for field_name, entry in cov_shift.items():
            st = cast(Mapping[str, Mapping[str, Any]], entry.get("site_stats", {})).get(s)
            m_rate = _to_float_or_none(site_miss_raw.get(s, {}).get(field_name))
            if st and m_rate is not None and 0.0 <= m_rate < 1.0:
                n_fin = int(st.get("n_finite", 0))
                if n_fin > 0:
                    site_n_map[s] = round(n_fin / (1.0 - m_rate))
                    break

    # Overview sample rows (with per-site N when known).
    if stratified and all(s in site_n_map for s in sites):
        site_ns = [site_n_map[s] for s in sites]
        n_supp = suppress_small_cells(
            [site_ns],
            small_cell_k=small_cell_k,
            row_totals=[n_rows],
            row_labels=["Samples (N)"],
            col_labels=sites,
        )
        suppressed_total += n_supp.n_primary_suppressed
        findings.extend(n_supp.findings)
        rows.append(_pad(["Samples (N)", _fmt_count(n_rows, small_cell_k), *n_supp.rows[0]]))
    else:
        rows.append(_pad(["Samples (N)", _fmt_count(n_rows, small_cell_k)]))
    rows.append(_pad(["Unique patients (N)", _fmt_count(n_patients, small_cell_k)]))

    # Numeric covariate shift summaries.
    n_omitted = False
    for field_name in sorted(cov_shift):
        entry = cov_shift[field_name]
        site_stats = cast(Mapping[str, Mapping[str, Any]], entry.get("site_stats", {}))
        overall_text = "N/A"
        if site_stats:
            valid_entries = [
                (float(s["mean"]), int(s.get("n_finite", 0)))
                for s in site_stats.values()
                if _is_finite_number(s.get("mean")) and int(s.get("n_finite", 0)) > 0
            ]
            valid_n = sum(n for _, n in valid_entries)
            if valid_n > 0:
                weighted_mean = sum(m * n for m, n in valid_entries) / valid_n
                missing_implied = n_rows - valid_n
                if small_cell_k > 0 and 0 < missing_implied < small_cell_k:
                    # Omit (n=...) so Samples (N) - valid_n cannot invert a masked '<k' cell.
                    overall_text = f"mean {weighted_mean:.{decimals}f}"
                    n_omitted = True
                else:
                    overall_text = (
                        f"mean {weighted_mean:.{decimals}f} (n={_fmt_count(valid_n, small_cell_k)})"
                    )
        row_cells = [field_name, overall_text]
        if stratified:
            for s in sites:
                st = site_stats.get(s)
                if not st or int(st.get("n_finite", 0)) == 0:
                    row_cells.append("N/A")
                else:
                    med = _to_float_or_none(st.get("median"))
                    iqr = _to_float_or_none(st.get("iqr"))
                    mean = _to_float_or_none(st.get("mean"))
                    sd = _to_float_or_none(st.get("std"))
                    if continuous_format == "median_iqr" and med is not None and iqr is not None:
                        row_cells.append(f"{med:.{decimals}f} (IQR {iqr:.{decimals}f})")
                    elif continuous_format == "mean_sd" and mean is not None and sd is not None:
                        row_cells.append(f"{mean:.{decimals}f} ({sd:.{decimals}f})")
                    elif (
                        med is not None and iqr is not None and mean is not None and sd is not None
                    ):
                        row_cells.append(
                            f"{med:.{decimals}f} (IQR {iqr:.{decimals}f}); "
                            f"{mean:.{decimals}f} ({sd:.{decimals}f})"
                        )
                    else:
                        row_cells.append("N/A")
            if include_smd:
                smd = _to_float_or_none(entry.get("max_abs_smd"))
                row_cells.append(f"{smd:.3f}" if smd is not None else "N/A")
        rows.append(_pad(row_cells))

    # Categorical site_class_counts with small-cell & complementary suppression check.
    pct_omitted = False
    if site_class_counts:
        all_labels = sorted({str(lbl) for counts in site_class_counts.values() for lbl in counts})
        site_order = sites if stratified else sorted(site_class_counts)
        matrix: list[list[int]] = []
        row_totals: list[int] = []
        for lbl in all_labels:
            counts_row = [int(site_class_counts.get(s, {}).get(lbl, 0)) for s in site_order]
            matrix.append(counts_row)
            row_totals.append(sum(counts_row))
        col_totals = [
            sum(matrix[r][c] for r in range(len(all_labels))) for c in range(len(site_order))
        ]
        supp = suppress_small_cells(
            matrix,
            small_cell_k=small_cell_k,
            row_totals=row_totals if stratified else None,
            col_totals=col_totals if stratified else None,
            row_labels=all_labels,
            col_labels=site_order,
        )
        suppressed_total += supp.n_primary_suppressed
        findings.extend(supp.findings)
        total_overall = sum(row_totals)
        row_has_supp = [
            any(supp.rows[r][c].startswith("<") for c in range(len(site_order)))
            or (small_cell_k > 0 and 0 < row_totals[r] < small_cell_k)
            for r in range(len(all_labels))
        ]
        col_has_supp = [
            any(supp.rows[r][c].startswith("<") for r in range(len(all_labels)))
            or (small_cell_k > 0 and 0 < col_totals[c] < small_cell_k)
            for c in range(len(site_order))
        ]
        any_supp_table = any(row_has_supp) or any(col_has_supp)
        for r_idx, lbl in enumerate(all_labels):
            if row_has_supp[r_idx] or (not stratified and any_supp_table):
                overall_cell = _fmt_count(row_totals[r_idx], small_cell_k)
                pct_omitted = True
            else:
                overall_cell = _fmt_count_pct(row_totals[r_idx], total_overall, small_cell_k)
            row_cells = [f"Class: {lbl}", overall_cell]
            if stratified:
                for c_idx, _site in enumerate(site_order):
                    raw_c = matrix[r_idx][c_idx]
                    if supp.rows[r_idx][c_idx].startswith("<"):
                        row_cells.append(supp.rows[r_idx][c_idx])
                    elif col_has_supp[c_idx] or row_has_supp[r_idx]:
                        # Omit percentage so masked counts/totals cannot be recovered by n/pct.
                        row_cells.append(str(raw_c))
                        pct_omitted = True
                    else:
                        denom = col_totals[c_idx]
                        row_cells.append(
                            f"{raw_c} ({100.0 * raw_c / denom:.1f}%)" if denom > 0 else str(raw_c)
                        )
            rows.append(_pad(row_cells))

    # Missingness summary (suppress small implied counts and block rate back-calculation).
    if include_missingness:
        overall_miss = cast(Mapping[str, Any], audit_map.get("overall_missingness", {}))
        site_miss = site_miss_raw
        for field_name in sorted(overall_miss):
            rate = _to_float_or_none(overall_miss.get(field_name))
            ov_count: int | None = (
                round(rate * n_rows) if (rate is not None and n_rows > 0) else None
            )
            ov_small = small_cell_k > 0 and ov_count is not None and 0 < ov_count < small_cell_k

            site_counts_m: list[int | None] = []
            if stratified:
                for s in sites:
                    s_rate = _to_float_or_none(site_miss.get(s, {}).get(field_name))
                    s_n = site_n_map.get(s)
                    if s_rate is not None and s_n is not None and s_n > 0:
                        site_counts_m.append(round(s_rate * s_n))
                    else:
                        site_counts_m.append(None)

            m_supp_rows: tuple[str, ...] | None = None
            row_has_m_supp = ov_small
            if stratified and all(c is not None for c in site_counts_m):
                non_null_counts = [int(c) for c in site_counts_m if c is not None]
                m_supp = suppress_small_cells(
                    [non_null_counts],
                    small_cell_k=small_cell_k,
                    row_totals=[ov_count] if ov_count is not None else None,
                    row_labels=[f"Missing: {field_name}"],
                    col_labels=sites,
                )
                suppressed_total += m_supp.n_primary_suppressed
                findings.extend(m_supp.findings)
                m_supp_rows = m_supp.rows[0]
                row_has_m_supp = row_has_m_supp or m_supp.n_primary_suppressed > 0
            elif ov_small:
                suppressed_total += 1
                findings.append(
                    Finding(
                        code="privacy_small_cell_suppressed",
                        severity="info",
                        message=(
                            f"Suppressed small missingness cell for '{field_name}' "
                            f"as '<{small_cell_k}'."
                        ),
                    )
                )

            if ov_small:
                ov_str = f"<{small_cell_k}"
            elif rate is None:
                ov_str = "N/A"
            elif row_has_m_supp and ov_count is not None:
                ov_str = str(ov_count)
                pct_omitted = True
            else:
                ov_str = f"{100.0 * rate:.1f}%"

            row_cells = [f"Missing: {field_name}", ov_str]
            if stratified:
                for c_idx, s in enumerate(sites):
                    s_rate = _to_float_or_none(site_miss.get(s, {}).get(field_name))
                    if s_rate is None:
                        row_cells.append("N/A")
                    elif m_supp_rows is not None:
                        cell_tok = m_supp_rows[c_idx]
                        if cell_tok.startswith("<"):
                            row_cells.append(cell_tok)
                        elif row_has_m_supp:
                            row_cells.append(cell_tok)
                            pct_omitted = True
                        else:
                            row_cells.append(f"{100.0 * s_rate:.1f}%")
                    elif small_cell_k > 0 and s_rate > 0.0:
                        # Fail closed when per-site denominator is unknown.
                        row_cells.append("suppressed")
                        pct_omitted = True
                    else:
                        row_cells.append(f"{100.0 * s_rate:.1f}%")
            rows.append(_pad(row_cells))

    footnotes = [
        "Source: CohortAuditResult summary (population SD ddof=0).",
        "Small-cell suppression: "
        + (
            f"cells with 0 < n < {small_cell_k} masked as '<{small_cell_k}'."
            if small_cell_k > 0
            else "disabled (small_cell_k=0; public synthetic data only)."
        ),
        "Research use only; not a medical device or clinical decision-support tool.",
    ]
    if pct_omitted:
        footnotes.append(
            "Percentages omitted in rows or columns containing suppressed small cells "
            "to prevent back-calculation."
        )
    if n_omitted:
        footnotes.append(
            "Valid sample counts (n) omitted for covariates with suppressed missingness "
            "to prevent back-calculation."
        )
    if suppressed_total > 0:
        footnotes.append(f"Primary small cells suppressed: {suppressed_total}.")

    return PublicationTable(
        table_id=table_id,
        title=title,
        caption=title,
        headers=tuple(headers),
        rows=tuple(rows),
        footnotes=tuple(footnotes),
        small_cell_k=small_cell_k,
        findings=tuple(findings),
        suppressed_cell_count=suppressed_total,
    )


def _build_table1_from_arrays(
    *,
    continuous: Mapping[str, np.ndarray],
    categorical: Mapping[str, Sequence[Any]],
    n_samples: int,
    n_patients: int,
    site_ids: Sequence[str] | None,
    continuous_format: ContinuousFormat,
    small_cell_k: int,
    include_missingness: bool,
    include_smd: bool,
    title: str,
    table_id: str,
    decimals: int,
) -> PublicationTable:
    sites: list[str] = []
    site_arr: np.ndarray | None = None
    if site_ids is not None:
        if len(site_ids) != n_samples:
            raise InputError(
                f"site_ids length ({len(site_ids)}) must match sample count ({n_samples})."
            )
        site_list = [str(s) for s in site_ids]
        site_arr = np.asarray(site_list, dtype=object)
        sites = sorted(set(site_list))

    stratified = site_arr is not None and len(sites) >= 2
    headers: list[str] = ["Characteristic", "Overall"]
    if stratified:
        headers.extend(sites)
        if include_smd:
            headers.append("Max |SMD|")

    rows: list[tuple[str, ...]] = []
    findings: list[Finding] = []
    suppressed_total = 0
    pct_omitted = False

    def _pad(cells: list[str]) -> tuple[str, ...]:
        while len(cells) < len(headers):
            cells.append("")
        return tuple(cells)

    # Sample count row with small-cell check across sites.
    if stratified and site_arr is not None:
        site_ns = [int(np.count_nonzero(site_arr == s)) for s in sites]
        n_supp = suppress_small_cells(
            [site_ns],
            small_cell_k=small_cell_k,
            row_totals=[n_samples],
            row_labels=["N"],
            col_labels=sites,
        )
        suppressed_total += n_supp.n_primary_suppressed
        findings.extend(n_supp.findings)
        rows.append(_pad(["N (samples)", _fmt_count(n_samples, small_cell_k), *n_supp.rows[0]]))
    else:
        rows.append(_pad(["N (samples)", _fmt_count(n_samples, small_cell_k)]))
    rows.append(_pad(["N (unique patients)", _fmt_count(n_patients, small_cell_k)]))

    # Continuous variables.
    for var_name in sorted(continuous):
        arr = np.asarray(continuous[var_name], dtype=np.float64)
        if arr.shape != (n_samples,):
            raise InputError(
                f"Continuous variable {var_name!r} has length {arr.shape}, expected ({n_samples},)."
            )
        row_cells = [var_name, _fmt_continuous(arr, fmt=continuous_format, decimals=decimals)]
        if stratified and site_arr is not None:
            per_site: dict[str, np.ndarray] = {}
            for s in sites:
                sub = arr[site_arr == s]
                per_site[s] = sub
                row_cells.append(_fmt_continuous(sub, fmt=continuous_format, decimals=decimals))
            if include_smd:
                smd = _max_pairwise_smd(per_site)
                row_cells.append(f"{smd:.3f}" if smd is not None else "N/A")
        rows.append(_pad(row_cells))

        if include_missingness:
            n_miss = int(np.count_nonzero(~np.isfinite(arr)))
            if n_miss > 0:
                ov_small = small_cell_k > 0 and 0 < n_miss < small_cell_k
                if stratified and site_arr is not None:
                    site_miss = [
                        int(np.count_nonzero(~np.isfinite(arr[site_arr == s]))) for s in sites
                    ]
                    m_supp = suppress_small_cells(
                        [site_miss],
                        small_cell_k=small_cell_k,
                        row_totals=[n_miss],
                        row_labels=[f"Missing ({var_name})"],
                        col_labels=sites,
                    )
                    suppressed_total += m_supp.n_primary_suppressed
                    findings.extend(m_supp.findings)
                    row_has_m_supp = ov_small or m_supp.n_primary_suppressed > 0
                    ov_cell = (
                        _fmt_count(n_miss, small_cell_k)
                        if row_has_m_supp
                        else _fmt_count_pct(n_miss, n_samples, small_cell_k)
                    )
                    if row_has_m_supp:
                        pct_omitted = True
                    miss_cells = [f"  Missing ({var_name})", ov_cell]
                    for c_idx, s in enumerate(sites):
                        denom = int(np.count_nonzero(site_arr == s))
                        raw_m = site_miss[c_idx]
                        if m_supp.rows[0][c_idx].startswith("<"):
                            miss_cells.append(m_supp.rows[0][c_idx])
                        elif row_has_m_supp:
                            miss_cells.append(str(raw_m))
                        else:
                            miss_cells.append(
                                f"{raw_m} ({100.0 * raw_m / denom:.1f}%)"
                                if denom > 0
                                else "0 (0.0%)"
                            )
                else:
                    if ov_small:
                        suppressed_total += 1
                        findings.append(
                            Finding(
                                code="privacy_small_cell_suppressed",
                                severity="info",
                                message=(
                                    f"Suppressed small missingness cell for '{var_name}' "
                                    f"as '<{small_cell_k}'."
                                ),
                            )
                        )
                    miss_cells = [
                        f"  Missing ({var_name})",
                        _fmt_count_pct(n_miss, n_samples, small_cell_k),
                    ]
                rows.append(_pad(miss_cells))

    # Categorical variables.
    for cat_name in sorted(categorical):
        raw_vals = list(categorical[cat_name])
        if len(raw_vals) != n_samples:
            raise InputError(
                f"Categorical variable {cat_name!r} has length {len(raw_vals)}, "
                f"expected {n_samples}."
            )
        norm_vals: list[str | None] = [
            None
            if (v is None or (isinstance(v, float) and math.isnan(v)) or str(v) == "")
            else str(v)
            for v in raw_vals
        ]
        levels = sorted({v for v in norm_vals if v is not None})
        n_miss = sum(1 for v in norm_vals if v is None)

        if stratified and site_arr is not None:
            matrix = [
                [
                    sum(
                        1
                        for idx in range(n_samples)
                        if site_arr[idx] == s and norm_vals[idx] == lvl
                    )
                    for s in sites
                ]
                for lvl in levels
            ]
            row_totals = [sum(r) for r in matrix]
            col_totals = [sum(matrix[r][c] for r in range(len(levels))) for c in range(len(sites))]
            if levels:
                supp = suppress_small_cells(
                    matrix,
                    small_cell_k=small_cell_k,
                    row_totals=row_totals,
                    col_totals=col_totals,
                    row_labels=[f"{cat_name}={lvl}" for lvl in levels],
                    col_labels=sites,
                )
                suppressed_total += supp.n_primary_suppressed
                findings.extend(supp.findings)
                row_has_supp = [
                    any(supp.rows[r][c].startswith("<") for c in range(len(sites)))
                    or (small_cell_k > 0 and 0 < row_totals[r] < small_cell_k)
                    for r in range(len(levels))
                ]
                col_has_supp = [
                    any(supp.rows[r][c].startswith("<") for r in range(len(levels)))
                    or (small_cell_k > 0 and 0 < col_totals[c] < small_cell_k)
                    for c in range(len(sites))
                ]
                for r_idx, lvl in enumerate(levels):
                    if row_has_supp[r_idx]:
                        ov_cell = _fmt_count(row_totals[r_idx], small_cell_k)
                        pct_omitted = True
                    else:
                        ov_cell = _fmt_count_pct(
                            row_totals[r_idx], n_samples - n_miss, small_cell_k
                        )
                    row_cells = [f"{cat_name}: {lvl}", ov_cell]
                    for c_idx, _s in enumerate(sites):
                        raw_c = matrix[r_idx][c_idx]
                        if supp.rows[r_idx][c_idx].startswith("<"):
                            row_cells.append(supp.rows[r_idx][c_idx])
                        elif col_has_supp[c_idx] or row_has_supp[r_idx]:
                            # Omit percentage so masked counts/totals cannot be recovered by n/pct.
                            row_cells.append(str(raw_c))
                            pct_omitted = True
                        else:
                            denom = col_totals[c_idx]
                            row_cells.append(
                                f"{raw_c} ({100.0 * raw_c / denom:.1f}%)"
                                if denom > 0
                                else str(raw_c)
                            )
                    rows.append(_pad(row_cells))
        else:
            lvl_counts = [sum(1 for v in norm_vals if v == lvl) for lvl in levels]
            any_cat_supp = small_cell_k > 0 and any(0 < cnt < small_cell_k for cnt in lvl_counts)
            for lvl, cnt in zip(levels, lvl_counts, strict=True):
                if small_cell_k > 0 and 0 < cnt < small_cell_k:
                    suppressed_total += 1
                    findings.append(
                        Finding(
                            code="privacy_small_cell_suppressed",
                            severity="info",
                            message=(
                                f"Suppressed small cell for '{cat_name}: {lvl}' "
                                f"as '<{small_cell_k}'."
                            ),
                        )
                    )
                if any_cat_supp:
                    cell_txt = _fmt_count(cnt, small_cell_k)
                    pct_omitted = True
                else:
                    cell_txt = _fmt_count_pct(cnt, n_samples - n_miss, small_cell_k)
                rows.append(_pad([f"{cat_name}: {lvl}", cell_txt]))

        if include_missingness and n_miss > 0:
            ov_small = small_cell_k > 0 and 0 < n_miss < small_cell_k
            if stratified and site_arr is not None:
                site_cat_miss = [
                    sum(1 for i in range(n_samples) if site_arr[i] == s and norm_vals[i] is None)
                    for s in sites
                ]
                m_supp = suppress_small_cells(
                    [site_cat_miss],
                    small_cell_k=small_cell_k,
                    row_totals=[n_miss],
                    row_labels=[f"Missing ({cat_name})"],
                    col_labels=sites,
                )
                suppressed_total += m_supp.n_primary_suppressed
                findings.extend(m_supp.findings)
                row_has_m_supp = ov_small or m_supp.n_primary_suppressed > 0
                ov_cell = (
                    _fmt_count(n_miss, small_cell_k)
                    if row_has_m_supp
                    else _fmt_count_pct(n_miss, n_samples, small_cell_k)
                )
                if row_has_m_supp:
                    pct_omitted = True
                miss_cells = [f"  Missing ({cat_name})", ov_cell]
                for c_idx, s in enumerate(sites):
                    denom = int(np.count_nonzero(site_arr == s))
                    raw_m = site_cat_miss[c_idx]
                    if m_supp.rows[0][c_idx].startswith("<"):
                        miss_cells.append(m_supp.rows[0][c_idx])
                    elif row_has_m_supp:
                        miss_cells.append(str(raw_m))
                    else:
                        miss_cells.append(
                            f"{raw_m} ({100.0 * raw_m / denom:.1f}%)" if denom > 0 else "0 (0.0%)"
                        )
            else:
                if ov_small:
                    suppressed_total += 1
                    findings.append(
                        Finding(
                            code="privacy_small_cell_suppressed",
                            severity="info",
                            message=(
                                f"Suppressed small missingness cell for '{cat_name}' "
                                f"as '<{small_cell_k}'."
                            ),
                        )
                    )
                miss_cells = [
                    f"  Missing ({cat_name})",
                    _fmt_count_pct(n_miss, n_samples, small_cell_k),
                ]
            rows.append(_pad(miss_cells))

    fmt_desc = {
        "median_iqr": "median [IQR]",
        "mean_sd": "mean (SD, ddof=0)",
        "both": "median [IQR]; mean (SD, ddof=0)",
    }[continuous_format]
    footnotes = [
        f"Continuous variables reported as {fmt_desc}; categorical variables as n (%).",
        "Small-cell suppression: "
        + (
            f"cells with 0 < n < {small_cell_k} masked as '<{small_cell_k}'."
            if small_cell_k > 0
            else "disabled (small_cell_k=0; public synthetic data only)."
        ),
        "Research use only; not a medical device or clinical decision-support tool.",
    ]
    if pct_omitted:
        footnotes.append(
            "Percentages omitted in rows or columns containing suppressed small cells "
            "to prevent back-calculation."
        )
    if suppressed_total > 0:
        footnotes.append(f"Primary small cells suppressed: {suppressed_total}.")

    return PublicationTable(
        table_id=table_id,
        title=title,
        caption=title,
        headers=tuple(headers),
        rows=tuple(rows),
        footnotes=tuple(footnotes),
        small_cell_k=small_cell_k,
        findings=tuple(findings),
        suppressed_cell_count=suppressed_total,
    )


def build_table1_cohort_summary(
    source: Any,
    *,
    site_ids: Sequence[str] | None = None,
    categorical: Mapping[str, Sequence[Any]] | None = None,
    continuous_format: ContinuousFormat = "median_iqr",
    small_cell_k: int = 5,
    include_missingness: bool = True,
    include_smd: bool = True,
    decimals: int = 2,
    title: str = "Table 1. Cohort Summary",
    table_id: str = "table1_cohort_summary",
) -> PublicationTable:
    """Build a deterministic Table 1 cohort balance summary with small-cell suppression.

    Accepts a :class:`~pynumbra.core.tabular.FeatureTable`, a
    :class:`~pynumbra.core.cohort_audit.CohortAuditResult`, or a structured
    cohort mapping (serialized ``CohortAuditResult``, ``{"rows": [...]}``, or
    column-oriented ``{"continuous": {...}, "categorical": {...}, "site_ids": [...]}``).
    """
    if continuous_format not in _VALID_CONTINUOUS_FORMATS:
        raise InputError(
            f"Unsupported continuous_format {continuous_format!r}; "
            f"expected one of {sorted(_VALID_CONTINUOUS_FORMATS)}."
        )
    k = _validate_small_cell_k(small_cell_k)

    # 1. FeatureTable-shaped object (duck-typed to avoid circular imports).
    if (
        hasattr(source, "feature_names")
        and hasattr(source, "values")
        and hasattr(source, "sample_ids")
        and hasattr(source, "patient_ids")
    ):
        vals = np.asarray(source.values, dtype=np.float64)
        names = tuple(str(n) for n in source.feature_names)
        continuous_map = {names[j]: vals[:, j] for j in range(len(names))}
        n_samples = len(source.sample_ids)
        n_patients = len(set(str(p) for p in source.patient_ids))
        return _build_table1_from_arrays(
            continuous=continuous_map,
            categorical=categorical or {},
            n_samples=n_samples,
            n_patients=n_patients,
            site_ids=site_ids,
            continuous_format=continuous_format,
            small_cell_k=k,
            include_missingness=include_missingness,
            include_smd=include_smd,
            title=title,
            table_id=table_id,
            decimals=decimals,
        )

    # 2. CohortAuditResult or serialized mapping.
    if hasattr(source, "numeric_covariate_shift") and hasattr(source, "to_dict"):
        return _extract_cohort_audit_table1(
            source.to_dict(),
            continuous_format=continuous_format,
            small_cell_k=k,
            include_missingness=include_missingness,
            include_smd=include_smd,
            title=title,
            table_id=table_id,
            decimals=decimals,
        )

    if isinstance(source, Mapping):
        mapping = cast(Mapping[str, Any], source)
        if any(
            key in mapping
            for key in ("numeric_covariate_shift", "site_class_counts", "overall_missingness")
        ):
            return _extract_cohort_audit_table1(
                mapping,
                continuous_format=continuous_format,
                small_cell_k=k,
                include_missingness=include_missingness,
                include_smd=include_smd,
                title=title,
                table_id=table_id,
                decimals=decimals,
            )

        if "continuous" in mapping or "categorical" in mapping:
            cont_raw = cast(Mapping[str, Sequence[Any]], mapping.get("continuous", {}))
            cat_raw = dict(cast(Mapping[str, Sequence[Any]], mapping.get("categorical", {})))
            if categorical:
                cat_raw.update(categorical)
            cont_map = {
                str(key): np.asarray(vals, dtype=np.float64) for key, vals in cont_raw.items()
            }
            n_samples = (
                len(next(iter(cont_map.values())))
                if cont_map
                else (len(next(iter(cat_raw.values()))) if cat_raw else 0)
            )
            if n_samples == 0:
                raise InputError("Cohort mapping must contain at least one observation.")
            resolved_sites = site_ids if site_ids is not None else mapping.get("site_ids")
            patient_ids = mapping.get("patient_ids")
            n_patients = (
                len(set(str(p) for p in patient_ids)) if patient_ids is not None else n_samples
            )
            return _build_table1_from_arrays(
                continuous=cont_map,
                categorical=cat_raw,
                n_samples=n_samples,
                n_patients=n_patients,
                site_ids=resolved_sites,
                continuous_format=continuous_format,
                small_cell_k=k,
                include_missingness=include_missingness,
                include_smd=include_smd,
                title=title,
                table_id=table_id,
                decimals=decimals,
            )

        if "rows" in mapping:
            raw_rows = list(cast(Sequence[Mapping[str, Any]], mapping["rows"]))
            if not raw_rows:
                raise InputError("Cohort mapping 'rows' must be non-empty.")
            n_samples = len(raw_rows)
            all_keys = sorted({str(key) for r in raw_rows for key in r})
            resolved_sites = (
                list(site_ids)
                if site_ids is not None
                else (
                    [str(r.get("site_id", "unknown")) for r in raw_rows]
                    if "site_id" in all_keys
                    else None
                )
            )
            n_patients = (
                len({str(r.get("patient_id")) for r in raw_rows if r.get("patient_id") is not None})
                if "patient_id" in all_keys
                else n_samples
            )
            cont_map: dict[str, np.ndarray] = {}
            cat_map: dict[str, Sequence[Any]] = dict(categorical or {})
            skip_keys = {"site_id", "patient_id", "case_id", "sample_id"}
            for key in all_keys:
                if key in skip_keys:
                    continue
                vals = [r.get(key) for r in raw_rows]
                non_null = [v for v in vals if v is not None and v != ""]
                if non_null and all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) for v in non_null
                ):
                    cont_map[key] = np.asarray(
                        [np.nan if (v is None or v == "") else float(v) for v in vals],
                        dtype=np.float64,
                    )
                else:
                    cat_map[key] = vals
            return _build_table1_from_arrays(
                continuous=cont_map,
                categorical=cat_map,
                n_samples=n_samples,
                n_patients=n_patients,
                site_ids=resolved_sites,
                continuous_format=continuous_format,
                small_cell_k=k,
                include_missingness=include_missingness,
                include_smd=include_smd,
                title=title,
                table_id=table_id,
                decimals=decimals,
            )

    raise ContractViolationError(
        "Unsupported source for build_table1_cohort_summary; expected FeatureTable, "
        "CohortAuditResult, or structured cohort mapping."
    )


def _rows_from_site_classification(
    payload: Mapping[str, Any],
    source_label: str,
    small_cell_k: int,
    decimals: int,
) -> list[tuple[str, str, str, str, str]]:
    out: list[tuple[str, str, str, str, str]] = []
    if "pooled_auroc" in payload:
        out.append(
            (
                source_label,
                "Pooled",
                _fmt_count(int(payload.get("n_samples", 0)), small_cell_k),
                "AUROC",
                _fmt_point_ci(
                    payload.get("pooled_auroc"),
                    payload.get("pooled_auroc_ci_low"),
                    payload.get("pooled_auroc_ci_high"),
                    decimals=decimals,
                ),
            )
        )
    for metric_key, metric_label in (
        ("pooled_brier_score", "Brier Score"),
        ("pooled_ece", "ECE"),
        ("pooled_oe_ratio", "O/E Ratio"),
        ("pooled_calibration_intercept", "CITL"),
        ("pooled_calibration_slope", "Calibration Slope"),
    ):
        if metric_key in payload and _is_finite_number(payload.get(metric_key)):
            out.append(
                (
                    source_label,
                    "Pooled",
                    _fmt_count(int(payload.get("n_samples", 0)), small_cell_k),
                    metric_label,
                    _fmt_point_ci(payload.get(metric_key), decimals=decimals),
                )
            )
    for s in cast(Sequence[Mapping[str, Any]], payload.get("site_summaries", ())):
        site_id = str(s.get("site_id", "unknown"))
        n_str = _fmt_count(int(s.get("n_samples", 0)), small_cell_k)
        out.append(
            (
                source_label,
                site_id,
                n_str,
                "AUROC",
                _fmt_point_ci(
                    s.get("auroc"),
                    s.get("auroc_ci_low"),
                    s.get("auroc_ci_high"),
                    decimals=decimals,
                ),
            )
        )
        if _is_finite_number(s.get("brier_score")):
            out.append(
                (
                    source_label,
                    site_id,
                    n_str,
                    "Brier Score",
                    _fmt_point_ci(s.get("brier_score"), decimals=decimals),
                )
            )
        if _is_finite_number(s.get("oe_ratio")):
            out.append(
                (
                    source_label,
                    site_id,
                    n_str,
                    "O/E Ratio",
                    _fmt_point_ci(s.get("oe_ratio"), decimals=decimals),
                )
            )
    return out


def _rows_from_site_survival(
    payload: Mapping[str, Any],
    source_label: str,
    small_cell_k: int,
    decimals: int,
) -> list[tuple[str, str, str, str, str]]:
    out: list[tuple[str, str, str, str, str]] = []
    n_pooled = _fmt_count(int(payload.get("n_samples", 0)), small_cell_k)
    ev_pooled = _fmt_count(int(payload.get("n_events", 0)), small_cell_k)
    if "pooled_c_index" in payload:
        out.append(
            (
                source_label,
                "Pooled",
                f"{n_pooled} ({ev_pooled} events)",
                "C-index",
                _fmt_point_ci(
                    payload.get("pooled_c_index"),
                    payload.get("pooled_c_index_ci_low"),
                    payload.get("pooled_c_index_ci_high"),
                    decimals=decimals,
                ),
            )
        )
    for key, label in (
        ("pooled_ipcw_auroc", "IPCW AUROC"),
        ("pooled_ipcw_brier_score", "IPCW Brier"),
        ("pooled_oe_ratio", "O/E Ratio"),
    ):
        if _is_finite_number(payload.get(key)):
            out.append(
                (
                    source_label,
                    "Pooled",
                    f"{n_pooled} ({ev_pooled} events)",
                    label,
                    _fmt_point_ci(payload.get(key), decimals=decimals),
                )
            )
    for s in cast(Sequence[Mapping[str, Any]], payload.get("site_summaries", ())):
        site_id = str(s.get("site_id", "unknown"))
        n_s = _fmt_count(int(s.get("n_samples", 0)), small_cell_k)
        ev_s = _fmt_count(int(s.get("n_events", 0)), small_cell_k)
        out.append(
            (
                source_label,
                site_id,
                f"{n_s} ({ev_s} events)",
                "C-index",
                _fmt_point_ci(
                    s.get("c_index"),
                    s.get("c_index_ci_low"),
                    s.get("c_index_ci_high"),
                    decimals=decimals,
                ),
            )
        )
    return out


def _rows_from_instance_segmentation(
    payload: Mapping[str, Any],
    source_label: str,
    small_cell_k: int,
    decimals: int,
) -> list[tuple[str, str, str, str, str]]:
    n_cases = _fmt_count(int(payload.get("n_cases", 0)), small_cell_k)
    return [
        (
            source_label,
            "Cohort",
            n_cases,
            "F1 Score",
            _fmt_point_ci(
                payload.get("f1_score"),
                payload.get("f1_score_ci_low"),
                payload.get("f1_score_ci_high"),
                decimals=decimals,
            ),
        ),
        (
            source_label,
            "Cohort",
            n_cases,
            "Precision",
            _fmt_point_ci(payload.get("precision"), decimals=decimals),
        ),
        (
            source_label,
            "Cohort",
            n_cases,
            "Recall",
            _fmt_point_ci(payload.get("recall"), decimals=decimals),
        ),
        (
            source_label,
            "Cohort",
            n_cases,
            "Mean Penalized Instance Dice",
            _fmt_point_ci(
                payload.get("mean_penalized_instance_dice"),
                payload.get("mean_penalized_instance_dice_ci_low"),
                payload.get("mean_penalized_instance_dice_ci_high"),
                decimals=decimals,
            ),
        ),
        (
            source_label,
            "Cohort",
            n_cases,
            "Mean FP / Case",
            _fmt_point_ci(payload.get("mean_false_positives_per_case"), decimals=decimals),
        ),
        (
            source_label,
            "Cohort",
            n_cases,
            "Total Volume MAE (cc)",
            _fmt_point_ci(payload.get("total_volume_mae_cc"), decimals=decimals),
        ),
    ]


def _rows_from_audit_report(
    report_map: Mapping[str, Any],
    small_cell_k: int,
    decimals: int,
) -> tuple[list[tuple[str, str, str, str, str]], list[str]]:
    rows: list[tuple[str, str, str, str, str]] = []
    notes: list[str] = []
    digest = report_map.get("content_digest")
    if isinstance(digest, str) and digest:
        notes.append(f"Provenance: AuditReport digest={digest[:16]}...")
    sections = cast(Mapping[str, Mapping[str, Any]], report_map.get("sections", {}))

    if "site_classification" in sections:
        rows.extend(
            _rows_from_site_classification(
                sections["site_classification"], "site_classification", small_cell_k, decimals
            )
        )
    if "site_survival" in sections:
        rows.extend(
            _rows_from_site_survival(
                sections["site_survival"], "site_survival", small_cell_k, decimals
            )
        )
    if "calibration" in sections:
        cal = sections["calibration"]
        n_s = (
            _fmt_count(int(cal.get("n_samples", 0)), small_cell_k) if "n_samples" in cal else "N/A"
        )
        for key, label in (
            ("brier_score", "Brier Score"),
            ("expected_calibration_error", "ECE"),
            ("oe_ratio", "O/E Ratio"),
            ("calibration_intercept", "CITL"),
            ("calibration_slope", "Calibration Slope"),
        ):
            if _is_finite_number(cal.get(key)):
                rows.append(
                    (
                        "calibration",
                        "Pooled",
                        n_s,
                        label,
                        _fmt_point_ci(cal.get(key), decimals=decimals),
                    )
                )
    if "survival_calibration" in sections:
        scal = sections["survival_calibration"]
        n_s = (
            _fmt_count(int(scal.get("n_samples", 0)), small_cell_k)
            if "n_samples" in scal
            else "N/A"
        )
        for key, label in (
            ("ipcw_brier_score", "IPCW Brier"),
            ("oe_ratio", "O/E Ratio"),
            ("calibration_intercept", "Calibration Intercept"),
            ("calibration_slope", "Calibration Slope"),
        ):
            if _is_finite_number(scal.get(key)):
                rows.append(
                    (
                        "survival_calibration",
                        "Pooled",
                        n_s,
                        label,
                        _fmt_point_ci(scal.get(key), decimals=decimals),
                    )
                )
    if "external_validation" in sections:
        ext = sections["external_validation"]
        for site_name, cmps in sorted(cast(Mapping[str, Any], ext.get("comparisons", {})).items()):
            if not isinstance(cmps, Mapping):
                continue
            for metric_name, raw_cmp in sorted(cast(Mapping[str, Any], cmps).items()):
                if not isinstance(raw_cmp, Mapping):
                    continue
                cmp_data = cast(Mapping[str, Any], raw_cmp)
                ext_n = cmp_data.get("external_n_patients")
                n_str = (
                    _fmt_count(int(cast(int | float, ext_n)), small_cell_k)
                    if _is_finite_number(ext_n)
                    else "N/A"
                )
                rows.append(
                    (
                        "external_validation",
                        str(site_name),
                        n_str,
                        f"Delta {metric_name}",
                        _fmt_point_ci(
                            cmp_data.get("delta_mean"),
                            cmp_data.get("delta_ci_low"),
                            cmp_data.get("delta_ci_high"),
                            decimals=decimals,
                        ),
                    )
                )
    if "perturbation_stability" in sections:
        ps = sections["perturbation_stability"]
        n_s = _fmt_count(int(ps.get("n_samples", 0)), small_cell_k) if "n_samples" in ps else "N/A"
        for key, label in (
            ("spearman_rho", "Spearman rho"),
            ("icc_agreement", "ICC"),
            ("reclassification_rate", "Reclassification Rate"),
        ):
            if _is_finite_number(ps.get(key)):
                rows.append(
                    (
                        "perturbation_stability",
                        "Pooled",
                        n_s,
                        label,
                        _fmt_point_ci(ps.get(key), decimals=decimals),
                    )
                )
    if "decision_flip_audit" in sections:
        dfa = sections["decision_flip_audit"]
        n_s = _fmt_count(int(dfa.get("n_cases", 0)), small_cell_k) if "n_cases" in dfa else "N/A"
        if _is_finite_number(dfa.get("flip_rate")):
            rows.append(
                (
                    "decision_flip_audit",
                    "Pooled",
                    n_s,
                    "Flip Rate",
                    _fmt_point_ci(dfa.get("flip_rate"), decimals=decimals),
                )
            )
    return rows, notes


def _extract_table2_from_single(
    artifact: Any,
    *,
    small_cell_k: int,
    decimals: int,
    source_label: str | None = None,
) -> tuple[list[tuple[str, str, str, str, str]], list[str]]:
    payload: Mapping[str, Any]
    if isinstance(artifact, Mapping):
        payload = cast(Mapping[str, Any], artifact)
        inferred_label = source_label or "mapping"
    elif hasattr(artifact, "to_dict") and callable(artifact.to_dict):
        payload = cast(Mapping[str, Any], artifact.to_dict())
        inferred_label = source_label or type(artifact).__name__
    else:
        raise ContractViolationError(
            "Unsupported artifact for build_table2_evaluation_summary; expected AuditReport, "
            "SiteGeneralizationReport, SiteSurvivalResult, CohortInstanceSegmentationResult, "
            "or canonical metric mapping."
        )

    # AuditReport schema.
    if payload.get("schema") == "pynumbra.audit_report" or "sections" in payload:
        return _rows_from_audit_report(payload, small_cell_k, decimals)

    # SiteSurvivalResult schema.
    if "pooled_c_index" in payload:
        return (
            _rows_from_site_survival(payload, inferred_label, small_cell_k, decimals),
            [f"Provenance: {inferred_label} (multi-site survival evaluation)."],
        )

    # SiteGeneralizationReport / SiteClassificationResult schema.
    if "pooled_auroc" in payload or (
        "site_summaries" in payload and any("auroc" in s for s in payload.get("site_summaries", ()))
    ):
        return (
            _rows_from_site_classification(payload, inferred_label, small_cell_k, decimals),
            [f"Provenance: {inferred_label} (multi-site classification evaluation)."],
        )

    # CohortInstanceSegmentationResult schema.
    if "mean_penalized_instance_dice" in payload and "f1_score" in payload:
        return (
            _rows_from_instance_segmentation(payload, inferred_label, small_cell_k, decimals),
            [f"Provenance: {inferred_label} (cohort instance segmentation evaluation)."],
        )

    # Canonical generic rows mapping: {"rows": [{"source", "scope", "n", "metric", "value", ...}]}.
    if "rows" in payload and isinstance(payload["rows"], Sequence):
        rows: list[tuple[str, str, str, str, str]] = []
        for entry in cast(Sequence[Mapping[str, Any]], payload["rows"]):
            n_val = entry.get("n")
            n_str = (
                _fmt_count(int(n_val), small_cell_k)
                if isinstance(n_val, int) and not isinstance(n_val, bool)
                else str(n_val if n_val is not None else "N/A")
            )
            rows.append(
                (
                    str(entry.get("source", entry.get("model", inferred_label))),
                    str(entry.get("scope", entry.get("site", "Pooled"))),
                    n_str,
                    str(entry.get("metric", "metric")),
                    _fmt_point_ci(
                        entry.get("value"),
                        entry.get("ci_low"),
                        entry.get("ci_high"),
                        decimals=decimals,
                    ),
                )
            )
        return rows, [f"Provenance: {inferred_label} (canonical metric mapping)."]

    raise ContractViolationError(
        f"Unrecognized evaluation schema for Table 2 from {inferred_label!r}."
    )


def build_table2_evaluation_summary(
    source: Any,
    *,
    small_cell_k: int = 5,
    decimals: int = 3,
    title: str = "Table 2. Evaluation and External Validation Summary",
    table_id: str = "table2_evaluation_summary",
) -> PublicationTable:
    """Build a deterministic Table 2 evaluation summary formatted as ``point (95% CI)``.

    Accepts an :class:`~pynumbra.artifacts.report.AuditReport`,
    :class:`~pynumbra.evaluation.external.SiteGeneralizationReport`,
    :class:`~pynumbra.evaluation.external.SiteSurvivalResult`,
    :class:`~pynumbra.evaluation.instance_segmentation.CohortInstanceSegmentationResult`,
    canonical metric mapping, or a sequence of such artifacts.
    """
    k = _validate_small_cell_k(small_cell_k)
    items: list[Any]
    if isinstance(source, (list, tuple)):
        items = list(cast(Sequence[Any], source))
        if not items:
            raise InputError("build_table2_evaluation_summary requires at least one artifact.")
    else:
        items = [source]

    all_rows: list[tuple[str, str, str, str, str]] = []
    provenance_notes: list[str] = []
    for item in items:
        item_rows, item_notes = _extract_table2_from_single(item, small_cell_k=k, decimals=decimals)
        all_rows.extend(item_rows)
        for note in item_notes:
            if note not in provenance_notes:
                provenance_notes.append(note)

    if not all_rows:
        all_rows.append(("N/A", "N/A", "N/A", "No evaluation metrics supplied", "N/A"))

    footnotes = [
        "Values reported as point estimate (95% CI) where confidence intervals are available.",
        *provenance_notes,
        "Small-cell suppression: "
        + (
            f"counts with 0 < n < {k} masked as '<{k}'."
            if k > 0
            else "disabled (small_cell_k=0; public synthetic data only)."
        ),
        "Research use only; not a medical device or clinical decision-support tool.",
    ]

    return PublicationTable(
        table_id=table_id,
        title=title,
        caption=title,
        headers=("Source", "Scope / Site", "N", "Metric", "Estimate (95% CI)"),
        rows=tuple(all_rows),
        footnotes=tuple(footnotes),
        small_cell_k=k,
    )
