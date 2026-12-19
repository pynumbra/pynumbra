# SPDX-License-Identifier: Apache-2.0
"""Reusable public benchmark dataset loaders (cBioPortal JSON and OpenKBP CSV).

All loaders emit strictly pseudonymous IDs (``PAT_0000``, ``CASE_0000``) rather
than raw source cohort identifiers.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.image import ProcessingStep, SpatialImage
from pynumbra.core.splits import CaseRecord
from pynumbra.core.tabular import FeatureTable
from pynumbra.errors import ContractViolationError, InputError

__all__ = [
    "CBioportalCohort",
    "OpenKBPCase",
    "load_cbioportal_study_json",
    "load_openkbp_case_csv",
]


@dataclass(frozen=True, eq=False)
class CBioportalCohort:
    """Pseudonymized multi-omic and survival cohort parsed from a cBioPortal JSON bundle."""

    study_id: str
    sample_ids: tuple[str, ...]
    patient_ids: tuple[str, ...]
    clinical: FeatureTable
    mutations: FeatureTable
    transcriptomics: FeatureTable
    event_times_months: NDArray[np.float64]
    event_observed: NDArray[np.int64]
    case_records: tuple[CaseRecord, ...]

    def __post_init__(self) -> None:
        """Freeze survival arrays."""
        for name in ("event_times_months", "event_observed"):
            arr = np.array(getattr(self, name), copy=True)
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)


@dataclass(frozen=True, eq=False)
class OpenKBPCase:
    """Loaded OpenKBP head-and-neck CT, dose, possible-dose mask, and ROI masks."""

    case_id: str
    ct: SpatialImage
    dose: SpatialImage | None
    possible_dose_mask: SpatialImage | None
    masks: dict[str, SpatialImage]


def _parse_optional_float(val: str | None) -> float:
    if val is None or val in {"NA", "[Not Available]", "[Discrepancy]", ""}:
        return float("nan")
    try:
        out = float(val)
    except ValueError:
        return float("nan")
    return out if np.isfinite(out) else float("nan")


def _encode_clinical_attr(attr_id: str, raw_val: str | None) -> float:
    if raw_val is None or raw_val in {"NA", "[Not Available]", "[Discrepancy]", ""}:
        return float("nan")
    upper = attr_id.upper()
    if upper == "SEX":
        low = raw_val.strip().lower()
        if low == "male":
            return 1.0
        if low == "female":
            return 0.0
        return float("nan")
    if "HPV" in upper:
        low = raw_val.strip().lower()
        if "pos" in low:
            return 1.0
        if "neg" in low:
            return 0.0
        return float("nan")
    if "STAGE" in upper:
        s = raw_val.upper()
        for numeral, code in (("IV", 4.0), ("III", 3.0), ("II", 2.0), ("I", 1.0)):
            if numeral in s:
                return code
        return float("nan")
    return _parse_optional_float(raw_val)


def load_cbioportal_study_json(
    path: str | Path,
    *,
    clinical_attributes: Sequence[str] = (
        "AGE",
        "SEX",
        "CLINICAL_STAGE",
        "HPV_STATUS_P16",
        "SMOKING_PACK_YEARS",
    ),
    mutation_genes: Sequence[str] = ("TP53", "PIK3CA", "CDKN2A", "NOTCH1"),
    mrna_genes: Sequence[str] = ("EGFR", "CD274", "TP53", "CDKN2A"),
    survival_time_attr: str = "OS_MONTHS",
    survival_status_attr: str = "OS_STATUS",
) -> CBioportalCohort:
    """Parse a cBioPortal multi-omic JSON bundle into typed PyNumbra contracts.

    Raw cohort patient IDs are never preserved in output ``FeatureTable`` or
    ``CaseRecord`` identifiers; sequential pseudonymous IDs (``PAT_0000``) are
    generated instead.
    """
    p = Path(path)
    if not p.exists() or not p.is_file():
        raise InputError(f"cBioPortal JSON file does not exist: {p}")

    try:
        raw_obj: Any = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        raise InputError(f"Failed to parse JSON from {p.name}: {exc}") from exc

    if not isinstance(raw_obj, dict) or "patient_ids" not in raw_obj or "clinical" not in raw_obj:
        raise ContractViolationError(
            "cBioPortal JSON must be a dictionary containing 'patient_ids' and 'clinical'."
        )
    raw = cast(dict[str, Any], raw_obj)

    study_id = str(raw.get("study_id", "cbioportal_study"))
    raw_pids: list[str] = [str(pid) for pid in cast(Sequence[Any], raw["patient_ids"])]
    clin_map: dict[str, dict[str, str]] = {pid: {} for pid in raw_pids}
    for row_obj in cast(Sequence[dict[str, Any]], raw.get("clinical", [])):
        pid = str(row_obj.get("patientId", ""))
        if pid in clin_map:
            clin_map[pid][str(row_obj["clinicalAttributeId"])] = str(row_obj["value"])

    mut_counts: dict[str, dict[str, int]] = {pid: {} for pid in raw_pids}
    for row_obj in cast(Sequence[dict[str, Any]], raw.get("mutations", [])):
        pid = str(row_obj.get("patientId", ""))
        gene_info = cast(dict[str, Any], row_obj.get("gene") or {})
        gene_sym = str(gene_info.get("hugoGeneSymbol", row_obj.get("entrezGeneId", "")))
        if pid in mut_counts and gene_sym:
            mut_counts[pid][gene_sym] = mut_counts[pid].get(gene_sym, 0) + 1

    entrez_defaults = {
        7157: "TP53",
        5290: "PIK3CA",
        1029: "CDKN2A",
        4851: "NOTCH1",
        1956: "EGFR",
        29126: "CD274",
    }
    rna_map: dict[str, dict[str, float]] = {pid: {} for pid in raw_pids}
    for row_obj in cast(Sequence[dict[str, Any]], raw.get("mrna_zscores", [])):
        pid = str(row_obj.get("patientId", ""))
        raw_sym = row_obj.get("hugoGeneSymbol")
        entrez_val = row_obj.get("entrezGeneId")
        sym: str | None = (
            str(raw_sym)
            if raw_sym is not None
            else entrez_defaults.get(int(entrez_val) if entrez_val is not None else -1)
        )
        val = row_obj.get("value")
        if pid in rna_map and sym is not None and val is not None:
            rna_map[pid][sym] = float(val)

    kept_pids: list[str] = []
    times: list[float] = []
    events: list[int] = []
    for pid in raw_pids:
        cm = clin_map[pid]
        t_val = _parse_optional_float(cm.get(survival_time_attr))
        raw_ev = cm.get(survival_status_attr, "")
        if np.isnan(t_val) or t_val <= 0.0 or not raw_ev:
            continue
        kept_pids.append(pid)
        times.append(t_val)
        events.append(1 if raw_ev.startswith("1:") else 0)

    if not kept_pids:
        raise InputError(
            f"No patients with valid {survival_time_attr}/{survival_status_attr} found."
        )

    n_pat = len(kept_pids)
    sample_ids = tuple(f"CASE_{i:04d}" for i in range(n_pat))
    patient_ids = tuple(f"PAT_{i:04d}" for i in range(n_pat))

    clin_arr = np.array(
        [
            [_encode_clinical_attr(attr, clin_map[pid].get(attr)) for attr in clinical_attributes]
            for pid in kept_pids
        ],
        dtype=np.float64,
    )
    mut_arr = np.array(
        [
            [1.0 if mut_counts[pid].get(g, 0) > 0 else 0.0 for g in mutation_genes]
            for pid in kept_pids
        ],
        dtype=np.float64,
    )
    rna_arr = np.array(
        [[rna_map[pid].get(g, float("nan")) for g in mrna_genes] for pid in kept_pids],
        dtype=np.float64,
    )

    step = ProcessingStep(
        name="datasets.load_cbioportal_study",
        parameters={"study_id": study_id, "n_patients": n_pat},
    )
    clin_tbl = FeatureTable(
        modality="clinical",
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        feature_names=tuple(clinical_attributes),
        values=clin_arr,
        lineage=(step,),
    )
    mut_tbl = FeatureTable(
        modality="mutations",
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        feature_names=tuple(mutation_genes),
        values=mut_arr,
        lineage=(step,),
    )
    rna_tbl = FeatureTable(
        modality="transcriptomics",
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        feature_names=tuple(mrna_genes),
        values=rna_arr,
        lineage=(step,),
    )
    case_records = tuple(
        CaseRecord(case_id=sid, patient_id=pid, label=int(ev))
        for sid, pid, ev in zip(sample_ids, patient_ids, events, strict=True)
    )
    return CBioportalCohort(
        study_id=study_id,
        sample_ids=sample_ids,
        patient_ids=patient_ids,
        clinical=clin_tbl,
        mutations=mut_tbl,
        transcriptomics=rna_tbl,
        event_times_months=np.array(times, dtype=np.float64),
        event_observed=np.array(events, dtype=np.int64),
        case_records=case_records,
    )


def _read_sparse_openkbp_csv(
    csv_path: Path,
    shape: tuple[int, int, int],
    *,
    is_binary: bool,
    fill_value: float = 0.0,
) -> NDArray[Any]:
    out = (
        np.zeros(shape, dtype=np.bool_)
        if is_binary
        else np.full(shape, fill_value, dtype=np.float32)
    )
    n_vox = shape[0] * shape[1] * shape[2]
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or not first[0].isdigit():
                continue
            flat_idx = int(first)
            if flat_idx < 0 or flat_idx >= n_vox:
                raise InputError(f"OpenKBP sparse index {flat_idx} out of bounds for {shape}.")
            k, rem = divmod(flat_idx, shape[1] * shape[2])
            j, i = divmod(rem, shape[2])
            if is_binary:
                out[k, j, i] = True
            else:
                if len(row) < 2:
                    raise InputError(f"Missing numeric value in OpenKBP CSV row: {row}")
                out[k, j, i] = float(row[1])
    return out


def load_openkbp_case_csv(
    case_dir: str | Path,
    *,
    case_id: str = "OPENKBP_CASE",
    shape: tuple[int, int, int] = (128, 128, 128),
    spacing_mm: tuple[float, float, float] = (2.5, 3.90625, 3.90625),
    rois: Sequence[str] | None = None,
) -> OpenKBPCase:
    """Load an OpenKBP-formatted sparse CSV radiotherapy case into LPS ``SpatialImage``s.

    Parameters
    ----------
    case_dir : str | pathlib.Path
        Directory containing ``ct.csv``, optional ``dose.csv``,
        ``possible_dose_mask.csv``, and ROI mask CSVs (e.g., ``PTV70.csv``).
    case_id : str, optional
        Pseudonymous case identifier. Defaults to ``"OPENKBP_CASE"``.
    shape : tuple[int, int, int], optional
        3D grid shape in ``("slice", "row", "column")`` order.
    spacing_mm : tuple[float, float, float], optional
        Physical voxel spacing ``(slice_mm, row_mm, col_mm)``.
    rois : Sequence[str] | None, optional
        Explicit ROI stems to load; if ``None``, loads all remaining ``*.csv``
        mask files in ``case_dir``.
    """
    root = Path(case_dir)
    if not root.exists() or not root.is_dir():
        raise InputError(f"OpenKBP case directory does not exist: {root}")
    ct_path = root / "ct.csv"
    if not ct_path.is_file():
        raise InputError(f"Missing required OpenKBP file: {ct_path}")

    affine = np.diag([float(spacing_mm[2]), float(spacing_mm[1]), float(spacing_mm[0]), 1.0])
    # In SpatialGeometry LPS, col 0 = slice, col 1 = row, col 2 = col
    affine = np.array(
        [
            [0.0, 0.0, float(spacing_mm[2]), 0.0],
            [0.0, float(spacing_mm[1]), 0.0, 0.0],
            [float(spacing_mm[0]), 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    geom = SpatialGeometry(
        shape=shape,
        affine=affine,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
    )
    step = ProcessingStep(name="datasets.load_openkbp_csv", parameters={"shape": list(shape)})

    ct_arr = _read_sparse_openkbp_csv(ct_path, shape, is_binary=False, fill_value=-1000.0)
    ct_img = SpatialImage(array=ct_arr, geometry=geom, intensity_unit="HU", lineage=(step,))

    dose_path = root / "dose.csv"
    dose_img = (
        SpatialImage(
            array=_read_sparse_openkbp_csv(dose_path, shape, is_binary=False, fill_value=0.0),
            geometry=geom,
            intensity_unit="Gy",
            lineage=(step,),
        )
        if dose_path.is_file()
        else None
    )

    pdm_path = root / "possible_dose_mask.csv"
    pdm_img = (
        SpatialImage(
            array=_read_sparse_openkbp_csv(pdm_path, shape, is_binary=True),
            geometry=geom,
            intensity_unit="mask",
            lineage=(step,),
        )
        if pdm_path.is_file()
        else None
    )

    reserved = {"ct", "dose", "possible_dose_mask", "voxel_dimensions"}
    if rois is not None:
        roi_paths = [root / f"{name}.csv" for name in rois]
    else:
        roi_paths = sorted(p for p in root.glob("*.csv") if p.stem not in reserved)

    masks: dict[str, SpatialImage] = {}
    for rp in roi_paths:
        if not rp.is_file():
            raise InputError(f"Requested OpenKBP ROI file does not exist: {rp}")
        masks[rp.stem] = SpatialImage(
            array=_read_sparse_openkbp_csv(rp, shape, is_binary=True),
            geometry=geom,
            intensity_unit="mask",
            lineage=(step,),
        )

    return OpenKBPCase(
        case_id=case_id,
        ct=ct_img,
        dose=dose_img,
        possible_dose_mask=pdm_img,
        masks=masks,
    )
