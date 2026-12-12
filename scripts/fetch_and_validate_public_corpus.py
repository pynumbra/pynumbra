# SPDX-License-Identifier: Apache-2.0
"""Fetch and stress-test an eclectic local public validation corpus.

All downloaded datasets are stored under gitignored ``data/public_validation/``
and are never committed to the repository.

Run from the repository root::

    uv run python scripts/fetch_and_validate_public_corpus.py
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from pynumbra import (
    CaseRef,
    align_rt_case,
    build_case_manifest,
    discover_dicom_series,
    load_ct_series,
    load_rtdose,
    load_rtplan,
    load_rtstruct,
)
from pynumbra.errors import PyNumbraError

_NBIA_BASE = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
_CBIOPORTAL_BASE = "https://www.cbioportal.org/api"
_FORBIDDEN_MANIFEST_TERMS = (
    "PatientID",
    "PatientName",
    "InstitutionName",
    "/Users/",
    "data/public_validation",
)


def _http_get_json(url: str, *, timeout: int = 30) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict[str, Any], *, timeout: int = 30) -> Any:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_nbia_series(series_uid: str, dest_dir: Path, *, force: bool = False) -> Path:
    if dest_dir.exists() and any(dest_dir.glob("*.dcm")) and not force:
        return dest_dir
    if dest_dir.exists() and force:
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = f"{_NBIA_BASE}/getImage?SeriesInstanceUID={series_uid}"
    with urllib.request.urlopen(url, timeout=120) as resp:
        raw = resp.read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        for member in zf.infolist():
            if member.is_dir() or not member.filename.lower().endswith(".dcm"):
                continue
            target = dest_dir / Path(member.filename).name
            with zf.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    return dest_dir


def _extract_referenced_series_uids(rtstruct_path: Path) -> set[str]:
    import pydicom

    ds = pydicom.dcmread(rtstruct_path, stop_before_pixels=True)
    uids: set[str] = set()
    for ref_for in getattr(ds, "ReferencedFrameOfReferenceSequence", []):
        for ref_study in getattr(ref_for, "RTReferencedStudySequence", []):
            for ref_series in getattr(ref_study, "RTReferencedSeriesSequence", []):
                uid = getattr(ref_series, "SeriesInstanceUID", None)
                if uid:
                    uids.add(str(uid))
    return uids


def _fetch_pancreatic_rt_case(base_dir: Path, *, force: bool) -> Path:
    case_dir = base_dir / "tcia_pancreatic_ct_rt"
    series = _http_get_json(f"{_NBIA_BASE}/getSeries?Collection=Pancreatic-CT-CBCT-SEG")
    by_study: dict[str, list[dict[str, Any]]] = {}
    for s in series:
        by_study.setdefault(str(s["StudyInstanceUID"]), []).append(s)

    for items in by_study.values():
        mods = {str(x.get("Modality")) for x in items}
        if {"CT", "RTSTRUCT", "RTDOSE"}.issubset(mods):
            rtstructs = sorted(
                [x for x in items if x.get("Modality") == "RTSTRUCT"],
                key=lambda x: int(x.get("FileSize", 0)),
            )
            rtdoses = sorted(
                [x for x in items if x.get("Modality") == "RTDOSE"],
                key=lambda x: int(x.get("FileSize", 0)),
            )
            rtstruct_dir = _download_nbia_series(
                str(rtstructs[0]["SeriesInstanceUID"]), case_dir / "RTSTRUCT", force=force
            )
            _download_nbia_series(
                str(rtdoses[0]["SeriesInstanceUID"]), case_dir / "RTDOSE", force=force
            )
            dcm_files = sorted(rtstruct_dir.glob("*.dcm"))
            ref_uids = _extract_referenced_series_uids(dcm_files[0]) if dcm_files else set()
            cts = [x for x in items if x.get("Modality") == "CT"]
            matched = [x for x in cts if str(x["SeriesInstanceUID"]) in ref_uids]
            chosen_ct = matched[0] if matched else min(cts, key=lambda x: int(x.get("FileSize", 0)))
            _download_nbia_series(str(chosen_ct["SeriesInstanceUID"]), case_dir / "CT", force=force)
            return case_dir
    raise RuntimeError("No matching CT+RTSTRUCT+RTDOSE study found in Pancreatic-CT-CBCT-SEG.")


def _fetch_vestibular_schwannoma_case(base_dir: Path, *, force: bool) -> Path:
    case_dir = base_dir / "tcia_vestibular_mr_rt"
    series = _http_get_json(f"{_NBIA_BASE}/getSeries?Collection=Vestibular-Schwannoma-SEG")
    by_study: dict[str, list[dict[str, Any]]] = {}
    for s in series:
        by_study.setdefault(str(s["StudyInstanceUID"]), []).append(s)

    best_items: list[dict[str, Any]] | None = None
    best_size = float("inf")
    for items in by_study.values():
        mods = {str(x.get("Modality")) for x in items}
        if {"MR", "RTSTRUCT", "RTDOSE", "RTPLAN"}.issubset(mods):
            mr = min(
                [x for x in items if x.get("Modality") == "MR"],
                key=lambda x: int(x.get("FileSize", 0)),
            )
            sz = int(mr.get("FileSize", 0))
            if sz < best_size:
                best_size = sz
                best_items = items
    if best_items is None:
        raise RuntimeError("No matching MR+RT study found in Vestibular-Schwannoma-SEG.")

    for mod in ("MR", "RTSTRUCT", "RTDOSE", "RTPLAN"):
        chosen = min(
            [x for x in best_items if x.get("Modality") == mod],
            key=lambda x: int(x.get("FileSize", 0)),
        )
        _download_nbia_series(str(chosen["SeriesInstanceUID"]), case_dir / mod, force=force)
    return case_dir


def _fetch_nsclc_seg_case(base_dir: Path, *, force: bool) -> Path:
    case_dir = base_dir / "tcia_nsclc_ct_seg"
    series = _http_get_json(f"{_NBIA_BASE}/getSeries?Collection=NSCLC-Radiomics")
    by_study: dict[str, list[dict[str, Any]]] = {}
    for s in series:
        by_study.setdefault(str(s["StudyInstanceUID"]), []).append(s)

    best_items: list[dict[str, Any]] | None = None
    best_size = float("inf")
    for items in by_study.values():
        mods = {str(x.get("Modality")) for x in items}
        if {"CT", "RTSTRUCT", "SEG"}.issubset(mods):
            ct = min(
                [x for x in items if x.get("Modality") == "CT"],
                key=lambda x: int(x.get("FileSize", 0)),
            )
            sz = int(ct.get("FileSize", 0))
            if 5_000_000 <= sz < best_size:
                best_size = sz
                best_items = items
    if best_items is None:
        raise RuntimeError("No matching CT+RTSTRUCT+SEG study found in NSCLC-Radiomics.")

    for mod in ("CT", "RTSTRUCT", "SEG"):
        chosen = min(
            [x for x in best_items if x.get("Modality") == mod],
            key=lambda x: int(x.get("FileSize", 0)),
        )
        _download_nbia_series(str(chosen["SeriesInstanceUID"]), case_dir / mod, force=force)
    return case_dir


def _fetch_cbioportal_multiomics(base_dir: Path, *, force: bool) -> Path:
    out_dir = base_dir / "cbioportal_hnsc_tcga"
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_path = out_dir / "hnsc_tcga_sample.json"
    if bundle_path.exists() and not force:
        return bundle_path

    patients = _http_get_json(f"{_CBIOPORTAL_BASE}/studies/hnsc_tcga/patients?pageSize=60")
    patient_id_set = {str(p["patientId"]) for p in patients}
    samples = _http_get_json(f"{_CBIOPORTAL_BASE}/studies/hnsc_tcga/samples?pageSize=120")
    sample_ids = [str(s["sampleId"]) for s in samples if str(s["patientId"]) in patient_id_set]

    all_clinical = _http_get_json(
        f"{_CBIOPORTAL_BASE}/studies/hnsc_tcga/clinical-data?clinicalDataType=PATIENT&pageSize=2000"
    )
    clinical = [row for row in all_clinical if str(row.get("patientId")) in patient_id_set]
    # TP53 (7157), PIK3CA (5290), CDKN2A (1029), NOTCH1 (4851), EGFR (1956), CD274 (29126)
    entrez_genes = [7157, 5290, 1029, 4851, 1956, 29126]
    mutations = _http_post_json(
        f"{_CBIOPORTAL_BASE}/molecular-profiles/hnsc_tcga_mutations/mutations/fetch?projection=DETAILED",
        {"sampleIds": sample_ids, "entrezGeneIds": entrez_genes},
    )
    mrna = _http_post_json(
        (
            f"{_CBIOPORTAL_BASE}/molecular-profiles/"
            "hnsc_tcga_rna_seq_v2_mrna_median_Zscores/molecular-data/fetch"
        ),
        {"sampleIds": sample_ids, "entrezGeneIds": entrez_genes},
    )

    payload = {
        "study_id": "hnsc_tcga",
        "n_patients": len(patient_id_set),
        "n_samples": len(sample_ids),
        "clinical": clinical,
        "mutations": mutations,
        "mrna_zscores": mrna,
    }
    bundle_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return bundle_path


def _check_manifest_privacy(manifest_json: str) -> list[str]:
    return [term for term in _FORBIDDEN_MANIFEST_TERMS if term in manifest_json]


def _validate_imaging_case(name: str, case_dir: Path, *, expect_ct_error: bool = False) -> None:
    print(f"\n=== Validating {name} ===")
    disc = discover_dicom_series(case_dir, recursive=True)
    mods = [
        (s.series_key[:12], s.modality, s.n_instances, (s.rows, s.columns)) for s in disc.series
    ]
    print(f"Discovered {len(disc.series)} series (skipped={len(disc.skipped)}): {mods}")

    ct_obj = None
    try:
        ct_obj = load_ct_series(case_dir / ("MR" if expect_ct_error else "CT"))
        if expect_ct_error:
            print("  [UNEXPECTED] Expected CT loader to reject MR series, but it succeeded.")
        else:
            print(
                f"  CT loaded: shape={ct_obj.image.geometry.shape} "
                f"spacing={tuple(round(x, 3) for x in ct_obj.image.geometry.spacing)} "
                f"orientation={ct_obj.image.geometry.orientation_codes} "
                f"findings={[f.code for f in ct_obj.findings]}"
            )
            manifest = build_case_manifest(ct_obj, case=CaseRef(case_id=name))
            leaks = _check_manifest_privacy(manifest.to_json())
            src_hash = str(manifest.inputs["source_files_sha256"])[:12]
            print(f"  CaseManifest privacy leaks={leaks} hash={src_hash}")
    except PyNumbraError as exc:
        tag = "[EXPECTED REJECTION]" if expect_ct_error else "[CT LOAD ERROR]"
        print(f"  {tag} {type(exc).__name__}: {exc}")

    rtstruct_obj = None
    rtstruct_files = sorted((case_dir / "RTSTRUCT").glob("*.dcm"))
    if rtstruct_files:
        try:
            rtstruct_obj = load_rtstruct(rtstruct_files[0])
            print(
                f"  RTSTRUCT loaded: n_structures={len(rtstruct_obj.structure_names)} "
                f"sample_names={rtstruct_obj.structure_names[:5]}"
            )
        except PyNumbraError as exc:
            print(f"  [RTSTRUCT ERROR] {type(exc).__name__}: {exc}")

    rtdose_obj = None
    rtdose_files = sorted((case_dir / "RTDOSE").glob("*.dcm"))
    if rtdose_files:
        try:
            rtdose_obj = load_rtdose(rtdose_files[0])
            print(
                f"  RTDOSE loaded: shape={rtdose_obj.image.geometry.shape} "
                f"summation={rtdose_obj.dose_summation_type} "
                f"max_gy={float(rtdose_obj.image.array.max()):.2f}"
            )
        except PyNumbraError as exc:
            print(f"  [RTDOSE ERROR] {type(exc).__name__}: {exc}")

    rtplan_files = sorted((case_dir / "RTPLAN").glob("*.dcm"))
    if rtplan_files:
        try:
            rtplan_obj = load_rtplan(rtplan_files[0])
            print(
                f"  RTPLAN loaded: n_beams={rtplan_obj.n_beams} "
                f"n_fractions={rtplan_obj.n_fractions} "
                f"rx_gy={rtplan_obj.prescription_dose_gy}"
            )
        except PyNumbraError as exc:
            print(f"  [RTPLAN ERROR] {type(exc).__name__}: {exc}")

    if ct_obj is not None and (rtstruct_obj is not None or rtdose_obj is not None):
        candidate_rois = (
            [s.name for s in rtstruct_obj.structures if s.contours][:5]
            if rtstruct_obj is not None
            else []
        )
        try:
            aligned = align_rt_case(
                ct_obj,
                rtstruct=rtstruct_obj,
                rtdose=rtdose_obj,
                rois=candidate_rois if rtstruct_obj is not None else None,
            )
            print(
                f"  AlignedRTCase: masks={list(aligned.masks.keys())} "
                f"dose_resampled={aligned.dose_was_resampled} dvhs={len(aligned.dvhs)}"
            )
            for roi_name, dvh in aligned.dvhs.items():
                print(
                    f"    DVH {roi_name}: vol={dvh.volume_cc:.2f}cc "
                    f"mean={dvh.mean_gy:.2f}Gy D95={dvh.d95_gy:.2f}Gy"
                )
        except PyNumbraError as exc:
            print(f"  [ALIGN RT ERROR] {type(exc).__name__}: {exc}")
            if rtstruct_obj is not None and rtdose_obj is not None:
                # Probe individual ROIs so one edge-case contour does not hide valid ROIs.
                for roi_name in candidate_rois:
                    try:
                        aligned_one = align_rt_case(
                            ct_obj, rtstruct=rtstruct_obj, rtdose=rtdose_obj, rois=[roi_name]
                        )
                        for r_name, dvh in aligned_one.dvhs.items():
                            print(
                                f"    DVH {r_name}: vol={dvh.volume_cc:.2f}cc "
                                f"mean={dvh.mean_gy:.2f}Gy D95={dvh.d95_gy:.2f}Gy"
                            )
                    except PyNumbraError as roi_exc:
                        print(f"    [ROI {roi_name}] {type(roi_exc).__name__}: {roi_exc}")


def _validate_cbioportal_multiomics(bundle_path: Path) -> None:
    print("\n=== Validating cBioPortal hnsc_tcga Multi-Omics Sample ===")
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    clinical = data["clinical"]
    mutations = data["mutations"]
    mrna = data["mrna_zscores"]

    attrs: dict[str, int] = {}
    for row in clinical:
        attrs[row["clinicalAttributeId"]] = attrs.get(row["clinicalAttributeId"], 0) + 1
    gene_muts: dict[str, int] = {}
    for row in mutations:
        sym = row.get("gene", {}).get("hugoGeneSymbol", str(row.get("entrezGeneId")))
        gene_muts[sym] = gene_muts.get(sym, 0) + 1
    mrna_vals = [float(r["value"]) for r in mrna if r.get("value") is not None]

    print(
        f"Study={data['study_id']} patients={data['n_patients']} samples={data['n_samples']} "
        f"clinical_attrs={len(attrs)} mutations={len(mutations)} mrna_rows={len(mrna)}"
    )
    print(f"  Top clinical attrs populated: {sorted(attrs.items(), key=lambda kv: -kv[1])[:5]}")
    print(f"  Mutation counts (6-gene panel): {gene_muts}")
    if mrna_vals:
        print(f"  mRNA Z-score min={min(mrna_vals):.2f} max={max(mrna_vals):.2f}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch and validate local public corpus.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download datasets even if already cached in data/public_validation.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    corpus_dir = repo_root / "data" / "public_validation"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    pancreatic_dir = _fetch_pancreatic_rt_case(corpus_dir, force=args.force)
    vestibular_dir = _fetch_vestibular_schwannoma_case(corpus_dir, force=args.force)
    nsclc_dir = _fetch_nsclc_seg_case(corpus_dir, force=args.force)
    cbio_path = _fetch_cbioportal_multiomics(corpus_dir, force=args.force)

    _validate_imaging_case("pancreatic_ct_rt", pancreatic_dir)
    _validate_imaging_case("vestibular_mr_rt", vestibular_dir, expect_ct_error=True)
    _validate_imaging_case("nsclc_ct_seg", nsclc_dir)
    _validate_cbioportal_multiomics(cbio_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
