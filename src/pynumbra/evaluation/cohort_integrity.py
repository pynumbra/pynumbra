# SPDX-License-Identifier: Apache-2.0
"""Pre-modeling cohort, metadata, site-shift, and cross-source label integrity auditor."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import numpy as np

from pynumbra.core.findings import Finding
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "PLACEHOLDER_TOKENS",
    "CohortIntegrityReport",
    "LabelDiscordanceSummary",
    "SiteMissingnessRecord",
    "SiteShiftSummary",
    "audit_cohort_integrity",
]

PLACEHOLDER_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "0",
        "1",
        "na",
        "n/a",
        "nan",
        "none",
        "null",
        "unknown",
        "unk",
        "anon",
        "anonymous",
        "placeholder",
        "missing",
        "tbd",
        "default",
        "patient",
        "subject",
        "test",
        "-",
        "--",
    }
)
_PLACEHOLDER_TOKENS = PLACEHOLDER_TOKENS


def _anon_digest(value: str) -> str:
    """Return a short non-reversible SHA-256 prefix for count-only summaries."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]


def _json_float(value: float | None) -> float | None:
    if value is None:
        return None
    return float(value) if math.isfinite(value) else None


@dataclass(frozen=True, slots=True)
class SiteMissingnessRecord:
    """Site-stratified missingness statistics for one feature column."""

    site_id: str
    feature_name: str
    n_site_samples: int
    n_missing: int
    site_missing_rate: float
    global_missing_rate: float
    delta_vs_global: float
    spike_detected: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize missingness record to a strict JSON-compatible dictionary."""
        return {
            "site_id": self.site_id,
            "feature_name": self.feature_name,
            "n_site_samples": self.n_site_samples,
            "n_missing": self.n_missing,
            "site_missing_rate": _json_float(self.site_missing_rate),
            "global_missing_rate": _json_float(self.global_missing_rate),
            "delta_vs_global": _json_float(self.delta_vs_global),
            "spike_detected": self.spike_detected,
        }


@dataclass(frozen=True, slots=True)
class LabelDiscordanceSummary:
    """Cross-source binary/categorical label agreement summary."""

    source_a: str
    source_b: str
    n_paired: int
    n_discordant: int
    discordance_rate: float
    confusion_counts: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Serialize cross-source discordance summary to JSON."""
        return {
            "source_a": self.source_a,
            "source_b": self.source_b,
            "n_paired": self.n_paired,
            "n_discordant": self.n_discordant,
            "discordance_rate": _json_float(self.discordance_rate),
            "confusion_counts": dict(sorted(self.confusion_counts.items())),
        }


@dataclass(frozen=True, slots=True)
class SiteShiftSummary:
    """Prevalence and numeric covariate standardized mean difference across sites."""

    site_counts: dict[str, int]
    site_prevalence: dict[str, float]
    prevalence_gap: float | None
    max_covariate_smd: dict[str, float | None]
    shifted_covariates: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        """Serialize site prevalence and covariate shift summary to JSON."""
        return {
            "site_counts": dict(sorted(self.site_counts.items())),
            "site_prevalence": {k: _json_float(v) for k, v in sorted(self.site_prevalence.items())},
            "prevalence_gap": _json_float(self.prevalence_gap),
            "max_covariate_smd": {
                k: _json_float(v) for k, v in sorted(self.max_covariate_smd.items())
            },
            "shifted_covariates": list(self.shifted_covariates),
        }


@dataclass(frozen=True, slots=True)
class CohortIntegrityReport:
    """Deterministic, identifier-free pre-modeling cohort integrity audit report."""

    n_records: int
    n_unique_patients: int
    n_sites: int
    n_duplicate_record_ids: int
    n_duplicate_patient_timepoints: int
    n_collapsed_id_records: int
    n_placeholder_id_groups: int
    collapsed_group_digests: tuple[str, ...]
    site_missingness: tuple[SiteMissingnessRecord, ...]
    label_discordances: tuple[LabelDiscordanceSummary, ...]
    site_shift: SiteShiftSummary | None
    findings: tuple[Finding, ...]
    input_digest_sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize report strictly without raw patient or record identifiers."""
        return {
            "schema": "pynumbra.cohort_integrity.v1",
            "input_digest_sha256": self.input_digest_sha256,
            "n_records": self.n_records,
            "n_unique_patients": self.n_unique_patients,
            "n_sites": self.n_sites,
            "n_duplicate_record_ids": self.n_duplicate_record_ids,
            "n_duplicate_patient_timepoints": self.n_duplicate_patient_timepoints,
            "n_collapsed_id_records": self.n_collapsed_id_records,
            "n_placeholder_id_groups": self.n_placeholder_id_groups,
            "collapsed_group_digests": list(self.collapsed_group_digests),
            "site_missingness": [rec.to_dict() for rec in self.site_missingness],
            "label_discordances": [disc.to_dict() for disc in self.label_discordances],
            "site_shift": self.site_shift.to_dict() if self.site_shift is not None else None,
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, *, indent: int = 2) -> str:
        """Render deterministic strict RFC-8259 JSON representation."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, allow_nan=False)

    def to_markdown(self) -> str:
        """Render an identifier-free Markdown pre-modeling integrity report."""
        lines = [
            "# Pre-Modeling Cohort Integrity Audit",
            "",
            f"- **Input digest (SHA-256):** `{self.input_digest_sha256}`",
            f"- **Records:** {self.n_records}",
            f"- **Unique patients:** {self.n_unique_patients}",
            f"- **Sites:** {self.n_sites}",
            f"- **Duplicate record IDs:** {self.n_duplicate_record_ids}",
            f"- **Duplicate (patient, timepoint) pairs:** {self.n_duplicate_patient_timepoints}",
            f"- **Collapsed/placeholder ID records:** {self.n_collapsed_id_records}",
            "",
        ]
        if self.site_shift is not None:
            lines.extend(["## Site Counts & Prevalence", ""])
            lines.append("| Site | N | Event Prevalence |")
            lines.append("| --- | ---: | ---: |")
            for site in sorted(self.site_shift.site_counts):
                cnt = self.site_shift.site_counts[site]
                prev = self.site_shift.site_prevalence.get(site)
                prev_str = f"{prev:.3f}" if prev is not None and math.isfinite(prev) else "n/a"
                lines.append(f"| `{site}` | {cnt} | {prev_str} |")
            if self.site_shift.prevalence_gap is not None:
                lines.append("")
                lines.append(f"- **Prevalence gap:** {self.site_shift.prevalence_gap:.3f}")
            if self.site_shift.shifted_covariates:
                lines.append(
                    "- **Shifted covariates (SMD >= threshold):** "
                    + ", ".join(f"`{c}`" for c in self.site_shift.shifted_covariates)
                )
            lines.append("")

        spikes = [r for r in self.site_missingness if r.spike_detected]
        if spikes:
            lines.extend(["## Site-Stratified Missingness Spikes", ""])
            lines.append("| Site | Feature | Site Rate | Global Rate | Delta |")
            lines.append("| --- | --- | ---: | ---: | ---: |")
            for rec in spikes:
                lines.append(
                    f"| `{rec.site_id}` | `{rec.feature_name}` | "
                    f"{rec.site_missing_rate:.3f} | {rec.global_missing_rate:.3f} | "
                    f"{rec.delta_vs_global:+.3f} |"
                )
            lines.append("")

        if self.label_discordances:
            lines.extend(["## Cross-Source Label Discordance", ""])
            lines.append("| Source A | Source B | Paired N | Discordant N | Rate |")
            lines.append("| --- | --- | ---: | ---: | ---: |")
            for d in self.label_discordances:
                lines.append(
                    f"| `{d.source_a}` | `{d.source_b}` | {d.n_paired} | "
                    f"{d.n_discordant} | {d.discordance_rate:.3f} |"
                )
            lines.append("")

        lines.extend(["## Findings", ""])
        if not self.findings:
            lines.append("No integrity anomalies detected.")
        else:
            for f in self.findings:
                lines.append(f"- **[{f.severity.upper()}] `{f.code}`:** {f.message}")
        lines.append("")
        return "\n".join(lines)


def _is_missing_label(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(math.isnan(float(val.item() if isinstance(val, np.generic) else val)))
    return False


def _canon_label(val: Any) -> str:
    """Return a canonical string so numerically equal int/float/bool labels match."""
    item: object = cast("object", val.item()) if isinstance(val, np.generic) else val
    if isinstance(item, (bool, int)):
        return str(int(item))
    if isinstance(item, float):
        fval = float(item)
        if math.isfinite(fval) and fval.is_integer():
            return str(int(fval))
        return repr(fval)
    return str(item).strip()


def _compute_max_pairwise_smd(
    values: np.ndarray,
    sites: list[str],
    unique_sites: list[str],
) -> tuple[float | None, bool]:
    means_vars: list[tuple[float, float]] = []
    for site in unique_sites:
        mask = np.array([s == site for s in sites], dtype=np.bool_)
        col = values[mask]
        fin = col[np.isfinite(col)]
        if fin.size < 2:
            continue
        means_vars.append((float(np.mean(fin)), float(np.var(fin, ddof=1))))
    if len(means_vars) < 2:
        return None, False
    max_smd = 0.0
    has_inf = False
    for i in range(len(means_vars)):
        mu_i, var_i = means_vars[i]
        for j in range(i + 1, len(means_vars)):
            mu_j, var_j = means_vars[j]
            pooled_sd = math.sqrt(0.5 * (var_i + var_j))
            if pooled_sd <= 1e-12:
                if math.isclose(mu_i, mu_j, abs_tol=1e-12):
                    smd = 0.0
                else:
                    has_inf = True
                    smd = math.inf
            else:
                smd = abs(mu_i - mu_j) / pooled_sd
            if smd > max_smd:
                max_smd = smd
    if has_inf:
        return None, True
    return float(max_smd), False


def audit_cohort_integrity(
    *,
    patient_ids: Sequence[str],
    site_ids: Sequence[str] | None = None,
    record_ids: Sequence[str] | None = None,
    timepoints: Sequence[str | None] | None = None,
    features: FeatureTable | Mapping[str, Sequence[float | None]] | None = None,
    labels: Sequence[int | float | None] | None = None,
    label_sources: Mapping[str, Sequence[int | float | str | None]] | None = None,
    collapse_min_records: int = 5,
    missingness_spike_delta: float = 0.20,
    prevalence_gap_threshold: float = 0.15,
    smd_threshold: float = 0.25,
    discordance_threshold: float = 0.0,
) -> CohortIntegrityReport:
    """Audit cohort metadata, duplicates, ID collapse, missingness, labels, and site shifts.

    Outputs strictly privacy-safe, identifier-free summaries (raw ``patient_ids``
    and ``record_ids`` are hashed and never emitted in findings, JSON, or Markdown).

    Parameters
    ----------
    patient_ids : Sequence[str]
        Non-empty sequence of patient grouping identifiers (one per record).
    site_ids : Sequence[str] | None, optional
        Optional site/institution identifier aligned with ``patient_ids``.
    record_ids : Sequence[str] | None, optional
        Optional unique record/scan identifiers aligned with ``patient_ids``.
    timepoints : Sequence[str | None] | None, optional
        Optional timepoint labels aligned with ``patient_ids`` for detecting
        duplicate ``(patient_id, timepoint)`` entries.
    features : FeatureTable | Mapping[str, Sequence[float | None]] | None, optional
        Optional numeric covariate table for site-stratified missingness and SMD checks.
    labels : Sequence[int | float | None] | None, optional
        Optional binary outcome labels (``0``/``1``/``None``) for site prevalence checks.
    label_sources : Mapping[str, Sequence[int | str | None]] | None, optional
        Optional mapping of source name to label sequence for cross-source discordance.
    collapse_min_records : int, optional
        Minimum count for a single ``patient_id`` to be flagged as an ID-collapse anomaly
        (unless every record has a distinct ``timepoint``). Defaults to ``5``.
    missingness_spike_delta : float, optional
        Minimum increase in site missingness rate over global rate to flag a spike.
        Defaults to ``0.20``.
    prevalence_gap_threshold : float, optional
        Minimum max-minus-min site prevalence difference to emit a shift warning.
        Defaults to ``0.15``.
    smd_threshold : float, optional
        Minimum maximum pairwise standardized mean difference across sites to flag a
        covariate shift. Defaults to ``0.25``.
    discordance_threshold : float, optional
        Discordance rate threshold above which a warning finding is emitted. Defaults to ``0.0``.

    Returns
    -------
    CohortIntegrityReport
        Immutable, deterministic, identifier-free integrity report.
    """
    n_records = len(patient_ids)
    if n_records == 0:
        raise InputError("patient_ids must be non-empty.")
    if collapse_min_records < 2 or isinstance(collapse_min_records, bool):
        raise ContractViolationError("collapse_min_records must be an integer >= 2.")
    if not (0.0 < missingness_spike_delta <= 1.0):
        raise ContractViolationError("missingness_spike_delta must lie in (0, 1].")
    if not (0.0 < prevalence_gap_threshold <= 1.0):
        raise ContractViolationError("prevalence_gap_threshold must lie in (0, 1].")
    if not math.isfinite(smd_threshold) or smd_threshold <= 0.0:
        raise ContractViolationError("smd_threshold must be finite and > 0.")
    if not (0.0 <= discordance_threshold <= 1.0):
        raise ContractViolationError("discordance_threshold must lie in [0, 1].")

    p_norm = [str(p).strip() for p in patient_ids]
    if site_ids is not None:
        if len(site_ids) != n_records:
            raise InputError("site_ids length must match patient_ids length.")
        s_norm = [str(s).strip() or "MISSING_SITE" for s in site_ids]
    else:
        s_norm = ["ALL"] * n_records
    unique_sites = sorted(set(s_norm))

    if record_ids is not None and len(record_ids) != n_records:
        raise InputError("record_ids length must match patient_ids length.")
    if timepoints is not None and len(timepoints) != n_records:
        raise InputError("timepoints length must match patient_ids length.")
    if labels is not None and len(labels) != n_records:
        raise InputError("labels length must match patient_ids length.")

    # Normalize features matrix
    feat_names: tuple[str, ...] = ()
    feat_mat: np.ndarray | None = None
    if features is not None:
        if isinstance(features, FeatureTable):
            if features.n_samples != n_records:
                raise InputError(
                    f"features.n_samples ({features.n_samples}) != len(patient_ids) ({n_records})."
                )
            feat_names = features.feature_names
            feat_mat = np.asarray(features.values, dtype=np.float64)
        else:
            feat_names = tuple(sorted(features))
            if feat_names:
                cols: list[np.ndarray] = []
                for fname in feat_names:
                    seq = features[fname]
                    if len(seq) != n_records:
                        raise InputError(f"Feature {fname!r} length ({len(seq)}) != {n_records}.")
                    cols.append(
                        np.array(
                            [math.nan if v is None else float(v) for v in seq],
                            dtype=np.float64,
                        )
                    )
                feat_mat = np.column_stack(cols)

    findings: list[Finding] = []

    # 1. Duplicate record IDs
    n_dup_records = 0
    if record_ids is not None:
        rec_counts = Counter(str(r).strip() for r in record_ids)
        n_dup_records = sum(c - 1 for c in rec_counts.values() if c > 1)
        if n_dup_records > 0:
            findings.append(
                Finding(
                    code="duplicate_record_ids",
                    severity="warning",
                    message=f"Detected {n_dup_records} duplicate record ID occurrence(s).",
                )
            )

    # 2. Duplicate (patient_id, timepoint) pairs
    n_dup_pt = 0
    if timepoints is not None:
        pt_counts: Counter[tuple[str, str]] = Counter()
        for pid, tp in zip(p_norm, timepoints, strict=True):
            if tp is not None and str(tp).strip():
                pt_counts[(pid, str(tp).strip())] += 1
        n_dup_pt = sum(c - 1 for c in pt_counts.values() if c > 1)
        if n_dup_pt > 0:
            findings.append(
                Finding(
                    code="duplicate_patient_timepoints",
                    severity="warning",
                    message=(
                        f"Detected {n_dup_pt} duplicate (patient, timepoint) record(s); "
                        "verify deduplication prior to splitting."
                    ),
                )
            )

    # 3. Placeholder / collapsed patient IDs
    pid_indices: dict[str, list[int]] = defaultdict(list)
    for i, pid in enumerate(p_norm):
        pid_indices[pid].append(i)

    collapsed_digests: list[str] = []
    n_collapsed_records = 0
    n_placeholder_groups = 0
    for pid, idxs in sorted(pid_indices.items()):
        is_placeholder = pid.lower() in _PLACEHOLDER_TOKENS
        distinct_tps = (
            len(
                {
                    str(timepoints[i]).strip()
                    for i in idxs
                    if timepoints[i] is not None and str(timepoints[i]).strip()
                }
            )
            if timepoints is not None
            else 0
        )
        is_collapsed = is_placeholder or (
            len(idxs) >= collapse_min_records and distinct_tps < len(idxs)
        )
        if is_placeholder:
            n_placeholder_groups += 1
        if is_collapsed:
            n_collapsed_records += len(idxs)
            collapsed_digests.append(_anon_digest(pid))

    if collapsed_digests:
        findings.append(
            Finding(
                code="collapsed_patient_ids_detected",
                severity="warning",
                message=(
                    f"Detected {len(collapsed_digests)} collapsed/placeholder patient ID group(s) "
                    f"covering {n_collapsed_records} record(s) "
                    f"({n_placeholder_groups} placeholder token group(s))."
                ),
            )
        )

    # 4. Cross-site patient leakage check
    if site_ids is not None:
        pat_sites: dict[str, set[str]] = defaultdict(set)
        for pid, sid in zip(p_norm, s_norm, strict=True):
            pat_sites[pid].add(sid)
        n_cross_site = sum(1 for ss in pat_sites.values() if len(ss) > 1)
        if n_cross_site > 0:
            findings.append(
                Finding(
                    code="cross_site_patient_overlap",
                    severity="warning",
                    message=(
                        f"{n_cross_site} patient ID(s) appear across multiple sites; "
                        "leave-site-out validation would leak patient identity."
                    ),
                )
            )

    # 5. Site-stratified missingness spikes
    miss_records: list[SiteMissingnessRecord] = []
    if feat_mat is not None and feat_names:
        for col_idx, fname in enumerate(feat_names):
            col = feat_mat[:, col_idx]
            is_miss = ~np.isfinite(col)
            glob_rate = float(np.mean(is_miss))
            for site in unique_sites:
                smask = np.array([s == site for s in s_norm], dtype=np.bool_)
                n_s = int(np.count_nonzero(smask))
                n_m = int(np.count_nonzero(is_miss & smask))
                s_rate = n_m / float(n_s)
                delta = s_rate - glob_rate
                spike = len(unique_sites) >= 2 and delta >= missingness_spike_delta
                miss_records.append(
                    SiteMissingnessRecord(
                        site_id=site,
                        feature_name=fname,
                        n_site_samples=n_s,
                        n_missing=n_m,
                        site_missing_rate=s_rate,
                        global_missing_rate=glob_rate,
                        delta_vs_global=delta,
                        spike_detected=spike,
                    )
                )
        n_spikes = sum(1 for r in miss_records if r.spike_detected)
        if n_spikes > 0:
            findings.append(
                Finding(
                    code="site_missingness_spike",
                    severity="warning",
                    message=(
                        f"Detected {n_spikes} site-by-feature missingness spike(s) "
                        f"(>= {missingness_spike_delta:.2f} above global rate)."
                    ),
                )
            )

    # 6. Cross-source label discordance
    disc_records: list[LabelDiscordanceSummary] = []
    if label_sources is not None:
        src_names = sorted(label_sources)
        for sname in src_names:
            if len(label_sources[sname]) != n_records:
                raise InputError(
                    f"label_sources[{sname!r}] length ({len(label_sources[sname])}) != {n_records}."
                )
        for i in range(len(src_names)):
            for j in range(i + 1, len(src_names)):
                sa, sb = src_names[i], src_names[j]
                la, lb = label_sources[sa], label_sources[sb]
                n_paired = 0
                n_disc = 0
                conf: Counter[str] = Counter()
                for va, vb in zip(la, lb, strict=True):
                    if _is_missing_label(va) or _is_missing_label(vb):
                        continue
                    sa_val = _canon_label(va)
                    sb_val = _canon_label(vb)
                    n_paired += 1
                    conf[f"{sa_val}->{sb_val}"] += 1
                    if sa_val != sb_val:
                        n_disc += 1
                if n_paired > 0:
                    rate = n_disc / float(n_paired)
                    disc_records.append(
                        LabelDiscordanceSummary(
                            source_a=sa,
                            source_b=sb,
                            n_paired=n_paired,
                            n_discordant=n_disc,
                            discordance_rate=rate,
                            confusion_counts=dict(conf),
                        )
                    )
                    if rate > discordance_threshold:
                        findings.append(
                            Finding(
                                code="cross_source_label_discordance",
                                severity="warning",
                                message=(
                                    f"Label sources '{sa}' vs '{sb}' disagree on "
                                    f"{n_disc}/{n_paired} paired records ({rate:.3f})."
                                ),
                            )
                        )

    # 7. Site prevalence & covariate shifts
    site_shift: SiteShiftSummary | None = None
    if site_ids is not None or labels is not None:
        s_counts = dict(Counter(s_norm))
        s_prev: dict[str, float] = {}
        if labels is not None:
            for site in unique_sites:
                vals: list[float] = []
                for s_val, y_val in zip(s_norm, labels, strict=True):
                    if s_val == site and y_val is not None:
                        fv = float(y_val)
                        if not math.isfinite(fv) or fv not in (0.0, 1.0):
                            raise InputError("labels must contain only binary {0, 1} or None.")
                        vals.append(fv)
                if vals:
                    s_prev[site] = float(np.mean(vals))
        prev_gap: float | None = None
        if len(s_prev) >= 2:
            pv = list(s_prev.values())
            prev_gap = float(max(pv) - min(pv))
            if prev_gap >= prevalence_gap_threshold:
                findings.append(
                    Finding(
                        code="site_prevalence_shift",
                        severity="warning",
                        message=(
                            f"Outcome prevalence spans {min(pv):.3f}..{max(pv):.3f} across sites "
                            f"(gap={prev_gap:.3f} >= {prevalence_gap_threshold:.2f})."
                        ),
                    )
                )

        max_smds: dict[str, float | None] = {}
        shifted_covs: list[str] = []
        if feat_mat is not None and feat_names and len(unique_sites) >= 2:
            for col_idx, fname in enumerate(feat_names):
                smd, has_inf_smd = _compute_max_pairwise_smd(
                    feat_mat[:, col_idx], s_norm, unique_sites
                )
                max_smds[fname] = smd
                if has_inf_smd or (smd is not None and smd >= smd_threshold):
                    shifted_covs.append(fname)
            if shifted_covs:
                findings.append(
                    Finding(
                        code="site_covariate_shift",
                        severity="warning",
                        message=(
                            f"{len(shifted_covs)} covariate(s) show pairwise site SMD >= "
                            f"{smd_threshold:.2f}."
                        ),
                    )
                )

        site_shift = SiteShiftSummary(
            site_counts=s_counts,
            site_prevalence=s_prev,
            prevalence_gap=prev_gap,
            max_covariate_smd=max_smds,
            shifted_covariates=tuple(shifted_covs),
        )

    # Deterministic identifier-free input digest covering all integrity inputs
    canonical_features: list[list[float | str | None]] = []
    if feat_mat is not None:
        for row in feat_mat:
            row_vals: list[float | str | None] = []
            for raw_v in row.tolist():
                fv = float(raw_v)
                if math.isnan(fv):
                    row_vals.append(None)
                elif math.isinf(fv):
                    row_vals.append("inf" if fv > 0.0 else "-inf")
                else:
                    row_vals.append(fv)
            canonical_features.append(row_vals)
    canonical_label_sources: dict[str, list[str | None]] = {}
    if label_sources is not None:
        for sname in sorted(label_sources):
            canonical_label_sources[sname] = [
                None if _is_missing_label(v) else _canon_label(v) for v in label_sources[sname]
            ]
    hasher = hashlib.sha256()
    hasher.update(
        json.dumps(
            {
                "n_records": n_records,
                "n_unique_patients": len(pid_indices),
                "sites": s_norm,
                "patient_hashes": [_anon_digest(p) for p in p_norm],
                "record_hashes": (
                    [_anon_digest(str(r).strip()) for r in record_ids]
                    if record_ids is not None
                    else []
                ),
                "timepoints": (
                    ["" if tp is None else str(tp).strip() for tp in timepoints]
                    if timepoints is not None
                    else []
                ),
                "feature_names": list(feat_names),
                "feature_values": canonical_features,
                "labels": [
                    None if (v is None or math.isnan(float(v))) else float(v)
                    for v in (labels or ())
                ],
                "label_sources": canonical_label_sources,
            },
            sort_keys=True,
        ).encode("utf-8")
    )
    input_digest = hasher.hexdigest()

    return CohortIntegrityReport(
        n_records=n_records,
        n_unique_patients=len(pid_indices),
        n_sites=len(unique_sites),
        n_duplicate_record_ids=n_dup_records,
        n_duplicate_patient_timepoints=n_dup_pt,
        n_collapsed_id_records=n_collapsed_records,
        n_placeholder_id_groups=n_placeholder_groups,
        collapsed_group_digests=tuple(collapsed_digests),
        site_missingness=tuple(miss_records),
        label_discordances=tuple(disc_records),
        site_shift=site_shift,
        findings=tuple(findings),
        input_digest_sha256=input_digest,
    )
