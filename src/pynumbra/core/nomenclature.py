# SPDX-License-Identifier: Apache-2.0
"""AAPM TG-263 ROI nomenclature auditing and provenance-tracked ROI renaming."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pynumbra.core.findings import Finding
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.errors import ContractViolationError

__all__ = [
    "TG263AuditEntry",
    "TG263AuditResult",
    "audit_tg263_names",
    "map_roi_names",
]

_CANONICAL_OARS: frozenset[str] = frozenset(
    {
        "Brain",
        "Brainstem",
        "Bladder",
        "Bowel_Large",
        "Bowel_Small",
        "Cochlea_L",
        "Cochlea_R",
        "Duodenum",
        "Esophagus",
        "External",
        "Heart",
        "Kidney_L",
        "Kidney_R",
        "Larynx",
        "Liver",
        "Lung_L",
        "Lung_R",
        "Lungs",
        "Mandible",
        "OpticChiasm",
        "OpticNrv_L",
        "OpticNrv_R",
        "OralCavity",
        "Parotid_L",
        "Parotid_R",
        "Rectum",
        "SpinalCord",
        "Stomach",
    }
)
_TARGET_RE = re.compile(r"^(GTV|CTV|ITV|PTV)([_pni][A-Za-z0-9_]+)?$")
_PRV_RE = re.compile(r"^(SpinalCord|Brainstem|OpticChiasm|OpticNrv_[LR])_PRV\d{2}$")

_PAIRED_AMBIGUOUS_TOKENS: dict[str, str] = {
    "cochlea": "Cochlea_L / Cochlea_R",
    "kidney": "Kidney_L / Kidney_R",
    "lung": "Lung_L / Lung_R (or Lungs)",
    "opticnrv": "OpticNrv_L / OpticNrv_R",
    "opticnerve": "OpticNrv_L / OpticNrv_R",
    "parotid": "Parotid_L / Parotid_R",
}


def _extract_laterality(tokens: list[str]) -> str | None:
    if not tokens:
        return None
    last = tokens[-1]
    first = tokens[0]
    if last in {"l", "lt", "left"} or first in {"l", "lt", "left"}:
        return "L"
    if last in {"r", "rt", "right"} or first in {"r", "rt", "right"}:
        return "R"
    return None


def _suggest_tg263_name(raw_name: str) -> tuple[str | None, bool, str]:
    """Return ``(suggested_name, ambiguous, note)`` without guessing laterality."""
    s = raw_name.strip()
    if s in _CANONICAL_OARS or _TARGET_RE.match(s) or _PRV_RE.match(s):
        return s, False, "Matches canonical AAPM TG-263 pattern."

    low = s.lower()
    tokens = [tok for tok in re.split(r"[^a-z0-9]+", low) if tok]
    joined = "".join(tokens)
    lat = _extract_laterality(tokens)

    if "spinal" in tokens and "cord" in tokens:
        return "SpinalCord", False, "Standardized spinal cord nomenclature."
    if "brainstem" in joined:
        return "Brainstem", False, "Standardized brainstem nomenclature."
    if "chiasm" in joined:
        return "OpticChiasm", False, "Standardized optic chiasm nomenclature."
    if "esophagus" in tokens or "oesophagus" in tokens:
        return "Esophagus", False, "Standardized esophagus nomenclature."
    if "stomach" in tokens:
        return "Stomach", False, "Standardized stomach nomenclature."
    if "duodenum" in tokens:
        return "Duodenum", False, "Standardized duodenum nomenclature."
    if "bowel" in tokens:
        if any(t in tokens for t in ("sm", "small")):
            return "Bowel_Small", False, "Standardized small bowel nomenclature."
        if any(t in tokens for t in ("lg", "large", "colon")):
            return "Bowel_Large", False, "Standardized large bowel nomenclature."
        return None, True, "Ambiguous bowel compartment (Bowel_Small vs. Bowel_Large)."
    if "heart" in tokens:
        return "Heart", False, "Standardized heart nomenclature."
    if "liver" in tokens:
        return "Liver", False, "Standardized liver nomenclature."
    if "bladder" in tokens:
        return "Bladder", False, "Standardized bladder nomenclature."
    if "rectum" in tokens:
        return "Rectum", False, "Standardized rectum nomenclature."
    if "larynx" in tokens:
        return "Larynx", False, "Standardized larynx nomenclature."
    if "mandible" in tokens:
        return "Mandible", False, "Standardized mandible nomenclature."
    if "external" in tokens or "body" in tokens:
        return "External", False, "Standardized external body contour."

    paired_map = {
        "lung": "Lung",
        "parotid": "Parotid",
        "cochlea": "Cochlea",
        "kidney": "Kidney",
    }
    for key, canon_stem in paired_map.items():
        if key in tokens or key in joined:
            if key == "lung" and "lungs" in tokens:
                return "Lungs", False, "Standardized bilateral lungs nomenclature."
            if lat is not None:
                return f"{canon_stem}_{lat}", False, f"Standardized paired {canon_stem} ({lat})."
            return (
                None,
                True,
                f"Paired organ {canon_stem!r} lacks explicit laterality (_L vs. _R); "
                "refusing silent laterality inference.",
            )
    if "optic" in tokens and ("nerve" in tokens or "nrv" in tokens):
        if lat is not None:
            return f"OpticNrv_{lat}", False, f"Standardized paired OpticNrv ({lat})."
        return (
            None,
            True,
            "Paired organ 'OpticNrv' lacks explicit laterality (_L vs. _R); "
            "refusing silent laterality inference.",
        )

    m_tgt = re.match(r"^(gtv|ctv|itv|ptv)[-_ ]*([a-z0-9]+)?$", low)
    if m_tgt:
        prefix = m_tgt.group(1).upper()
        suffix = m_tgt.group(2)
        sug = f"{prefix}_{suffix}" if suffix else prefix
        return sug, False, "Normalized target volume casing and underscore separator."

    for tok_key, desc in _PAIRED_AMBIGUOUS_TOKENS.items():
        if tok_key in joined:
            return None, True, f"Ambiguous paired structure ({desc})."

    return None, False, "Unrecognized clinical ROI name; supply explicit mapping."


@dataclass(frozen=True)
class TG263AuditEntry:
    """Audit status for a single structure name."""

    raw_name: str
    compliant: bool
    suggested_name: str | None
    ambiguous: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize entry to a JSON-compatible dictionary."""
        return {
            "raw_name": self.raw_name,
            "compliant": self.compliant,
            "suggested_name": self.suggested_name,
            "ambiguous": self.ambiguous,
            "note": self.note,
        }


@dataclass(frozen=True)
class TG263AuditResult:
    """Summary of AAPM TG-263 compliance across a set of structure names."""

    entries: tuple[TG263AuditEntry, ...]
    n_compliant: int
    n_non_compliant: int
    n_ambiguous: int
    findings: tuple[Finding, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit summary to a JSON-compatible dictionary."""
        return {
            "n_total": len(self.entries),
            "n_compliant": self.n_compliant,
            "n_non_compliant": self.n_non_compliant,
            "n_ambiguous": self.n_ambiguous,
            "entries": [e.to_dict() for e in self.entries],
            "findings": [f.to_dict() for f in self.findings],
        }


def audit_tg263_names(names: Sequence[str]) -> TG263AuditResult:
    """Audit ROI structure names against AAPM TG-263 conventions without silent guessing.

    Parameters
    ----------
    names : Sequence[str]
        Structure names from an ``RTSTRUCT``, ``SEG``, or mask dictionary.

    Returns
    -------
    TG263AuditResult
        Per-ROI compliance status, deterministic canonical suggestions where
        unambiguous, and explicit ambiguity flags for paired organs lacking
        laterality.
    """
    if not names:
        raise ContractViolationError("audit_tg263_names requires at least one ROI name.")

    entries: list[TG263AuditEntry] = []
    n_comp = 0
    n_non = 0
    n_ambig = 0

    for raw in names:
        if type(raw) is not str or not raw.strip():
            raise ContractViolationError("All ROI names must be non-empty strings.")
        suggested, ambiguous, note = _suggest_tg263_name(raw)
        compliant = suggested == raw.strip() and not ambiguous
        if compliant:
            n_comp += 1
        else:
            n_non += 1
        if ambiguous:
            n_ambig += 1
        entries.append(
            TG263AuditEntry(
                raw_name=raw,
                compliant=compliant,
                suggested_name=suggested,
                ambiguous=ambiguous,
                note=note,
            )
        )

    findings: list[Finding] = []
    if n_non > 0:
        findings.append(
            Finding(
                code="tg263_noncompliant_rois",
                severity="warning",
                message=f"{n_non} of {len(entries)} ROI name(s) are not canonical TG-263.",
            )
        )
    if n_ambig > 0:
        findings.append(
            Finding(
                code="tg263_ambiguous_rois",
                severity="warning",
                message=(
                    f"{n_ambig} ROI name(s) are ambiguous (e.g., paired organ missing _L/_R); "
                    "explicit mapping is required."
                ),
            )
        )

    return TG263AuditResult(
        entries=tuple(entries),
        n_compliant=n_comp,
        n_non_compliant=n_non,
        n_ambiguous=n_ambig,
        findings=tuple(findings),
    )


def map_roi_names(
    masks: Mapping[str, SpatialImage],
    mapping: Mapping[str, str],
    *,
    require_all_mapped: bool = False,
) -> dict[str, SpatialImage]:
    """Explicitly rename ROI masks with recorded :class:`ProcessingStep` lineage.

    Parameters
    ----------
    masks : Mapping[str, SpatialImage]
        Dictionary of ROI boolean masks keyed by source ROI name.
    mapping : Mapping[str, str]
        Explicit ``{source_name: target_name}`` dictionary.
    require_all_mapped : bool, optional
        If ``True``, raise :class:`~pynumbra.errors.ContractViolationError` when
        any key in ``masks`` is absent from ``mapping``. Defaults to ``False``.

    Returns
    -------
    dict[str, SpatialImage]
        New dictionary keyed by mapped ROI names with appended lineage steps.
    """
    if not masks:
        raise ContractViolationError("masks must contain at least one ROI entry.")

    for src, dst in mapping.items():
        if type(src) is not str or not src.strip() or type(dst) is not str or not dst.strip():
            raise ContractViolationError("mapping keys and values must be non-empty strings.")

    if require_all_mapped:
        unmapped = [k for k in masks if k not in mapping]
        if unmapped:
            raise ContractViolationError(
                f"Unmapped ROI name(s) with require_all_mapped=True: {unmapped}."
            )

    out: dict[str, SpatialImage] = {}
    for raw_name, img in masks.items():
        if raw_name in mapping:
            new_name = mapping[raw_name].strip()
            step = ProcessingStep(
                name="nomenclature.map_roi_name",
                parameters={"source_name": raw_name, "target_name": new_name},
            )
            mapped_img = SpatialImage(
                array=img.array,
                geometry=img.geometry,
                intensity_unit=img.intensity_unit,
                lineage=(*img.lineage, step),
            )
        else:
            new_name = raw_name
            mapped_img = img

        if new_name in out:
            raise ContractViolationError(f"ROI name mapping collision on target name {new_name!r}.")
        out[new_name] = mapped_img
    return out
