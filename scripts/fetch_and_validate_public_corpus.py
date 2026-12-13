# SPDX-License-Identifier: Apache-2.0
"""Fetch and stress-test an eclectic local public validation corpus across all PyNumbra layers.

All downloaded datasets are stored under gitignored ``data/public_validation/``
and are never committed to the repository.

Run from the repository root::

    uv run python scripts/fetch_and_validate_public_corpus.py
"""

from __future__ import annotations

import argparse
import importlib
import io
import json
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from pynumbra import (
    AffineTransform,
    CaseMetricRecord,
    CaseRecord,
    CaseRef,
    ClinicalDocument,
    EvidenceSpan,
    ExtractedClaim,
    ExtractionRecord,
    FeatureTable,
    LongitudinalSeries,
    ModelTask,
    MonaiSlidingWindowAdapter,
    MultimodalCase,
    PyTorchModelAdapter,
    ScikitLearnModelAdapter,
    SpatialGeometry,
    SpatialImage,
    StudioCaseBundle,
    StudioSession,
    TargetSpec,
    TimepointRecord,
    aggregate_cohort_metrics,
    align_rt_case,
    build_case_manifest,
    build_dose_difference_map,
    build_error_map,
    build_run_manifest,
    calibration_metrics,
    compare_model_adapters,
    compute_displacement_jacobian,
    diagnose_layer_channels,
    discover_dicom_series,
    discover_failure_modes,
    ensemble_uncertainty,
    evaluate_classification,
    evaluate_dose_prediction,
    evaluate_external_validation,
    evaluate_longitudinal_change,
    evaluate_registration_qc,
    evaluate_segmentation,
    evaluate_structured_extraction,
    evaluate_survival,
    export_for_slicer,
    fit_reference_pca,
    group_split_cases,
    integrated_gradients,
    linear_cka,
    load_ct_series,
    load_nifti,
    load_rtdose,
    load_rtplan,
    load_rtstruct,
    resample_image,
    risk_coverage_curve,
    run_channel_ablation,
    run_modality_ablation,
    run_occlusion_intervention,
    trace_executed_graph,
)
from pynumbra.errors import (
    CapabilityError,
    ContractViolationError,
    GeometryError,
    PyNumbraError,
)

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
    required = ("CT", "RTSTRUCT", "RTDOSE")
    if (
        not force
        and case_dir.exists()
        and all(any((case_dir / m).glob("*.dcm")) for m in required if (case_dir / m).exists())
        and all((case_dir / m).exists() for m in required)
    ):
        return case_dir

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
    required = ("MR", "RTSTRUCT", "RTDOSE", "RTPLAN")
    if (
        not force
        and case_dir.exists()
        and all((case_dir / m).exists() and any((case_dir / m).glob("*.dcm")) for m in required)
    ):
        return case_dir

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

    for mod in required:
        chosen = min(
            [x for x in best_items if x.get("Modality") == mod],
            key=lambda x: int(x.get("FileSize", 0)),
        )
        _download_nbia_series(str(chosen["SeriesInstanceUID"]), case_dir / mod, force=force)
    return case_dir


def _fetch_nsclc_seg_case(base_dir: Path, *, force: bool) -> Path:
    case_dir = base_dir / "tcia_nsclc_ct_seg"
    required = ("CT", "RTSTRUCT", "SEG")
    if (
        not force
        and case_dir.exists()
        and all((case_dir / m).exists() and any((case_dir / m).glob("*.dcm")) for m in required)
    ):
        return case_dir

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

    for mod in required:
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
        existing = json.loads(bundle_path.read_text(encoding="utf-8"))
        if int(existing.get("n_patients", 0)) >= 100:
            return bundle_path

    patients = _http_get_json(f"{_CBIOPORTAL_BASE}/studies/hnsc_tcga/patients?pageSize=120")
    patient_ids = [str(p["patientId"]) for p in patients]
    patient_id_set = set(patient_ids)
    samples = _http_get_json(f"{_CBIOPORTAL_BASE}/studies/hnsc_tcga/samples?pageSize=250")
    sample_by_patient: dict[str, str] = {}
    for row in samples:
        pid = str(row["patientId"])
        if pid in patient_id_set and pid not in sample_by_patient:
            sample_by_patient[pid] = str(row["sampleId"])
    sample_ids = [sample_by_patient[pid] for pid in patient_ids if pid in sample_by_patient]

    clinical = _http_post_json(
        f"{_CBIOPORTAL_BASE}/studies/hnsc_tcga/clinical-data/fetch?clinicalDataType=PATIENT",
        {"ids": patient_ids},
    )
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
        "patient_ids": patient_ids,
        "sample_by_patient": sample_by_patient,
        "n_patients": len(patient_ids),
        "n_samples": len(sample_ids),
        "clinical": clinical,
        "mutations": mutations,
        "mrna_zscores": mrna,
    }
    bundle_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return bundle_path


def _check_manifest_privacy(manifest_json: str) -> list[str]:
    return [term for term in _FORBIDDEN_MANIFEST_TERMS if term in manifest_json]


def _validate_imaging_case(
    name: str,
    case_dir: Path,
    *,
    expect_ct_error: bool = False,
    verify_nifti_roundtrip: bool = False,
) -> tuple[Any, Any]:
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

    aligned = None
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

    if verify_nifti_roundtrip and aligned is not None:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = export_for_slicer(aligned, tmp, case=CaseRef(case_id=name))
            ct_rt = load_nifti(bundle["ct"], intensity_unit="HU")
            ct_max_diff = float(np.max(np.abs(ct_rt.array - aligned.ct.image.array)))
            affine_diff = float(
                np.max(np.abs(ct_rt.geometry.affine - aligned.ct.image.geometry.affine))
            )
            print(
                f"  Slicer/NIfTI roundtrip: files={len(bundle)} "
                f"ct_max_diff={ct_max_diff:.2e} affine_max_diff={affine_diff:.2e}"
            )
        if aligned.dose is not None and aligned.masks:
            _validate_dose_and_longitudinal_on_real_rt(aligned)
    return ct_obj, aligned


def _validate_dose_and_longitudinal_on_real_rt(aligned: Any) -> None:
    print("\n=== Validating v0.4 Dose Evaluation & Longitudinal QC on Real Pancreatic RT ===")
    ref_dose: SpatialImage = aligned.dose
    geom = ref_dose.geometry
    pred_dose = resample_image(
        ref_dose,
        geom,
        interpolation="linear",
        transform=AffineTransform.translation(3.0, 0.0, 0.0),
        fill_value=0.0,
    )
    diff_map = build_dose_difference_map(pred_dose, ref_dose)
    dose_res = evaluate_dose_prediction(
        pred_dose,
        ref_dose,
        rois=aligned.masks,
        case_ref=CaseRef(case_id="PANC-RT"),
    )
    assert any(f.code == "deliverability_not_inferred" for f in dose_res.findings)
    print(
        f"  3mm shift dose eval: global_MAE={dose_res.global_mae_gy:.3f}Gy "
        f"DVH_score={dose_res.dvh_score_gy:.3f}Gy diff_max={float(diff_map.array.max()):.2f}Gy"
    )

    # Registration QC on real CT spacing (both valid and folded Jacobian)
    sp = geom.spacing
    sub_shape = (16, 16, 16)
    kk, jj, ii = np.meshgrid(
        np.arange(sub_shape[0], dtype=np.float64) * sp[0],
        np.arange(sub_shape[1], dtype=np.float64) * sp[1],
        np.arange(sub_shape[2], dtype=np.float64) * sp[2],
        indexing="ij",
    )
    ok_disp = np.stack([np.zeros_like(kk), -0.02 * jj, -0.02 * ii], axis=0)
    bad_disp = np.stack([-2.0 * kk, np.zeros_like(jj), np.zeros_like(ii)], axis=0)
    qc_ok = evaluate_registration_qc(
        source_timepoint="tp14",
        target_timepoint="tp0",
        aligned_source_masks=aligned.masks,
        target_masks=aligned.masks,
        displacement_field_mm=ok_disp,
        spacing_mm=sp,
    )
    qc_bad = evaluate_registration_qc(
        source_timepoint="tp14",
        target_timepoint="tp0",
        displacement_field_mm=bad_disp,
        spacing_mm=sp,
    )
    assert float(compute_displacement_jacobian(bad_disp, sp).min()) < 0.0
    assert qc_ok.passed is True
    assert qc_bad.passed is False

    tp0 = TimepointRecord(
        case=CaseRef(case_id="PANC-01", timepoint="tp0"),
        relative_day=0.0,
        image=aligned.ct.image,
        masks=aligned.masks,
        dose=ref_dose,
    )
    tp_unverified = TimepointRecord(
        case=CaseRef(case_id="PANC-01", timepoint="tp14"),
        relative_day=14.0,
        image=aligned.ct.image,
        masks=aligned.masks,
        dose=pred_dose,
        registration_qc_passed=qc_bad.passed,
    )
    try:
        evaluate_longitudinal_change(LongitudinalSeries("PANC01", (tp0, tp_unverified)))
        qc_blocked = False
    except GeometryError:
        qc_blocked = True

    tp_verified = TimepointRecord(
        case=CaseRef(case_id="PANC-01", timepoint="tp14"),
        relative_day=14.0,
        image=aligned.ct.image,
        masks=aligned.masks,
        dose=pred_dose,
        registration_from_baseline=AffineTransform.translation(-3.0, 0.0, 0.0),
        registration_qc_passed=qc_ok.passed,
    )
    long_rep = evaluate_longitudinal_change(LongitudinalSeries("PANC01", (tp0, tp_verified)))
    bowel = long_rep.roi_changes["Bowel_sm_CBCT"]
    print(
        f"  Longitudinal QC: blocked_failed={qc_blocked} | elapsed={long_rep.elapsed_days:.0f}d "
        f"Bowel Dice={bowel.dice_between_timepoints:.3f} "
        f"shift={bowel.centroid_shift_norm_mm:.2f}mm dMean_delta={bowel.dmean_delta_gy:+.2f}Gy"
    )


def _validate_pytorch_eval_and_analysis_on_real_ct(aligned: Any) -> None:
    print("\n=== Validating PyTorch, Segmentation, Attribution, Uncertainty & RunManifest ===")
    torch = importlib.import_module("torch")
    nn = importlib.import_module("torch.nn")

    nonempty = [(k, v) for k, v in aligned.masks.items() if int(np.count_nonzero(v.array)) > 0]
    if not nonempty:
        print("  Skipped: no non-empty masks available.")
        return

    roi_name, full_mask = nonempty[-1]
    coords = np.argwhere(full_mask.array)
    center = np.round(np.mean(coords, axis=0)).astype(int)
    full_shape = aligned.ct.image.geometry.shape
    patch_shape = (16, 64, 64)
    slices: list[slice] = []
    for axis in range(3):
        half = patch_shape[axis] // 2
        start = max(0, min(int(center[axis]) - half, full_shape[axis] - patch_shape[axis]))
        slices.append(slice(start, start + patch_shape[axis]))

    ct_crop = aligned.ct.image.array[slices[0], slices[1], slices[2]].astype(np.float32)
    ref_crop = full_mask.array[slices[0], slices[1], slices[2]].astype(np.bool_)

    # Shift patch origin accurately to preserve real physical LPS geometry
    orig_aff = aligned.ct.image.geometry.affine
    offset_idx = np.array(
        [slices[0].start, slices[1].start, slices[2].start, 1.0], dtype=np.float64
    )
    patch_aff = orig_aff.copy()
    patch_aff[:3, 3] = (orig_aff @ offset_idx)[:3]
    patch_geom = SpatialGeometry(shape=patch_shape, affine=patch_aff)
    patch_img = SpatialImage(array=ct_crop, geometry=patch_geom, intensity_unit="HU")
    ref_img = SpatialImage(array=ref_crop, geometry=patch_geom, intensity_unit="mask")

    class _SimpleSegNet(nn.Module):  # type: ignore[misc]
        def __init__(self, bias_fg: float = -0.2) -> None:
            super().__init__()
            self.conv = nn.Conv3d(1, 2, kernel_size=3, padding=1)
            with torch.no_grad():
                self.conv.weight.zero_()
                self.conv.weight[0, 0, 1, 1, 1] = -0.004
                self.conv.weight[1, 0, 1, 1, 1] = 0.004
                self.conv.bias.copy_(torch.tensor([0.0, bias_fg], dtype=torch.float32))

        def forward(self, x: Any) -> Any:
            return self.conv(x)

    torch.manual_seed(0)
    adapter = PyTorchModelAdapter(
        _SimpleSegNet(),
        name="real-ct-seg-probe",
        task=ModelTask.SEGMENTATION,
        class_names=("bg", "fg"),
        apply_softmax=True,
    )
    insp = adapter.inspect(
        patch_img, layers=("conv",), retain_arrays=True, max_retained_bytes=2_000_000
    )
    probs = insp.prediction.probabilities["output"]
    pred_mask = SpatialImage(array=(probs[0, 1] >= 0.5), geometry=patch_geom, intensity_unit="mask")
    seg_metrics = evaluate_segmentation(pred_mask, ref_img, structure_name=roi_name)
    err_map = build_error_map(pred_mask, ref_img)

    fg_roi_target = TargetSpec(
        output_name="output",
        source="logits",
        class_index=1,
        reduction="mean",
        roi_mask=ref_crop,
        roi_source="ground_truth",
    )
    ig_res = integrated_gradients(adapter, patch_img, fg_roi_target, steps=8)

    occ_mask = np.zeros(patch_shape, dtype=np.bool_)
    occ_mask[6:10, 28:36, 28:36] = True
    occ_res = run_occlusion_intervention(
        adapter,
        patch_img,
        fg_roi_target,
        occlusion_mask=occ_mask,
        fill_value=-1000.0,
        matched_random_controls=2,
    )

    member2 = PyTorchModelAdapter(
        _SimpleSegNet(bias_fg=0.2),
        name="real-ct-seg-probe-m2",
        task=ModelTask.SEGMENTATION,
        class_names=("bg", "fg"),
        apply_softmax=True,
    )
    probs2 = member2.predict(patch_img).probabilities["output"]
    unc = ensemble_uncertainty([probs, probs2], class_axis=1)
    flat_p = unc.mean_probabilities[0, 1].ravel()
    flat_y = ref_crop.ravel().astype(np.int64)
    cal = calibration_metrics(flat_p, flat_y, n_bins=10)
    rc = risk_coverage_curve(unc.mutual_information[0].ravel(), (flat_p >= 0.5) != (flat_y == 1))

    run_m = build_run_manifest(
        run_id="real-nsclc-probe",
        workflow="pynumbra.public_validation",
        status="completed",
        model=adapter.spec.to_dict(),
        seed=0,
        input_digests={"ct_patch": aligned.ct.source_files_sha256},
        outputs={"dice": seg_metrics.dice, "ece": cal.expected_calibration_error},
    )
    print(
        f"  ROI={roi_name} patch={patch_shape} Dice={seg_metrics.dice:.3f} "
        f"SurfDice={seg_metrics.surface_dice:.3f} TP={int(np.count_nonzero(err_map.array == 1))}"
    )
    ig_conv_delta = ig_res.metrics["convergence_delta"]
    print(
        f"  Hook layer={insp.activations[0].layer_name} IG conv_delta={ig_conv_delta:.2e} "
        f"Occ delta={occ_res.metrics['target_delta']:.3f}"
    )
    print(
        f"  BALD max_MI={float(unc.mutual_information.max()):.4f} "
        f"ECE={cal.expected_calibration_error:.4f} AURC={rc.aurc:.4f} "
        f"cache_key={run_m.cache_key()[:12]}"
    )

    # Validate v0.6: executed computation graph, channel diagnostics/ablation, comparison & Studio
    ex_graph = trace_executed_graph(adapter, patch_img)
    ch_diag = diagnose_layer_channels(adapter, patch_img, layers=("conv",))
    ch_abl = run_channel_ablation(
        adapter,
        patch_img,
        "conv",
        fg_roi_target,
        matched_random_controls=1,
        seed=0,
    )
    ckpt_cmp = compare_model_adapters(
        adapter,
        member2,
        patch_img,
        target=fg_roi_target,
        layers=("conv",),
    )
    studio_sess = StudioSession(
        title="Public NSCLC CT Patch Validation Session",
        cases={
            "NSCLC_PATCH": StudioCaseBundle(
                case_id="NSCLC_PATCH",
                image=patch_img,
                reference_mask=ref_img,
                prediction_mask=pred_mask,
                error_map=err_map,
                overlay_map=SpatialImage(
                    array=unc.mutual_information[0].astype(np.float32),
                    geometry=patch_geom,
                    intensity_unit="nats",
                ),
                overlay_label="bald_mi",
                metrics={"dice": float(seg_metrics.dice)},
            )
        },
        model_spec=adapter.spec,
        executed_graph=ex_graph,
        channel_diagnostics=ch_diag,
        channel_ablation=ch_abl,
        checkpoint_comparison=ckpt_cmp,
        manifests=(run_m,),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        studio_sess.save(tmpdir)
        reloaded_sess = StudioSession.load(tmpdir)
        assert reloaded_sess.overview_dict()["n_cases"] == 1
    print(
        f"  v0.6 Graph nodes={len(ex_graph.nodes)} edges={len(ex_graph.edges)} "
        f"ChDiag={ch_diag.layers[0].n_channels} MaxAblDelta="
        f"{max(abs(e.target_delta) for e in ch_abl.entries):.3f} "
        f"CmpMaxDiff={ckpt_cmp.prediction_max_abs_diff:.3f} StudioRoundtrip=OK"
    )

    # Also test MonaiSlidingWindowAdapter over a larger (32, 96, 96) real NSCLC CT crop
    monai_nets = importlib.import_module("monai.networks.nets")
    monai_inferers = importlib.import_module("monai.inferers")
    sw_shape = (32, 96, 96)
    sw_slices: list[slice] = []
    for axis in range(3):
        half = sw_shape[axis] // 2
        start = max(0, min(int(center[axis]) - half, full_shape[axis] - sw_shape[axis]))
        sw_slices.append(slice(start, start + sw_shape[axis]))
    sw_crop = aligned.ct.image.array[sw_slices[0], sw_slices[1], sw_slices[2]].astype(np.float32)
    sw_ref = full_mask.array[sw_slices[0], sw_slices[1], sw_slices[2]].astype(np.bool_)
    sw_off = np.array([sw_slices[0].start, sw_slices[1].start, sw_slices[2].start, 1.0])
    sw_aff = orig_aff.copy()
    sw_aff[:3, 3] = (orig_aff @ sw_off)[:3]
    sw_geom = SpatialGeometry(shape=sw_shape, affine=sw_aff)
    sw_img = SpatialImage(array=sw_crop, geometry=sw_geom, intensity_unit="HU")
    sw_ref_img = SpatialImage(array=sw_ref, geometry=sw_geom, intensity_unit="mask")

    torch.manual_seed(0)
    monai_unet = monai_nets.UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(4, 8),
        strides=(2,),
        num_res_units=1,
    )
    sw_adapter = MonaiSlidingWindowAdapter(
        monai_unet,
        name="real-ct-monai-unet",
        roi_size=(16, 64, 64),
        sw_batch_size=2,
        overlap=0.25,
        mode="gaussian",
        class_names=("bg", "fg"),
        apply_softmax=True,
    )
    sw_bundle = sw_adapter.predict(sw_img, case_ref=CaseRef(case_id="NSCLC-SW"))
    monai_unet.eval()
    with torch.no_grad():
        x_t: Any = torch.from_numpy(sw_crop[np.newaxis, np.newaxis, ...])
        native_logits = monai_inferers.sliding_window_inference(
            inputs=x_t,
            roi_size=(16, 64, 64),
            sw_batch_size=2,
            predictor=monai_unet,
            overlap=0.25,
            mode="gaussian",
        ).numpy()
    sw_max_diff = float(np.max(np.abs(sw_bundle.logits["output"] - native_logits)))
    sw_pred = SpatialImage(
        array=(sw_bundle.probabilities["output"][0, 1] >= 0.5),
        geometry=sw_geom,
        intensity_unit="mask",
    )
    sw_seg = evaluate_segmentation(sw_pred, sw_ref_img, structure_name=roi_name)
    try:
        sw_adapter.inspect(sw_img, ("model",))
        sw_cap_rejected = False
    except CapabilityError:
        sw_cap_rejected = True
    print(
        f"  MONAI SlidingWindow crop={sw_shape} native_max_diff={sw_max_diff:.2e} "
        f"Dice={sw_seg.dice:.3f} inspect_rejected={sw_cap_rejected}"
    )


def _validate_cbioportal_multiomics(bundle_path: Path) -> None:
    print("\n=== Validating cBioPortal hnsc_tcga Multi-Omics, Survival & Ablation ===")
    data = json.loads(bundle_path.read_text(encoding="utf-8"))
    patient_ids: list[str] = list(data["patient_ids"])

    clin_map: dict[str, dict[str, str]] = {pid: {} for pid in patient_ids}
    for row in data["clinical"]:
        pid = str(row["patientId"])
        if pid in clin_map:
            clin_map[pid][str(row["clinicalAttributeId"])] = str(row["value"])

    mut_counts: dict[str, dict[str, int]] = {pid: {} for pid in patient_ids}
    for row in data["mutations"]:
        pid = str(row["patientId"])
        gene = str(row.get("gene", {}).get("hugoGeneSymbol", row.get("entrezGeneId")))
        if pid in mut_counts:
            mut_counts[pid][gene] = mut_counts[pid].get(gene, 0) + 1

    entrez_to_sym = {
        7157: "TP53",
        5290: "PIK3CA",
        1029: "CDKN2A",
        4851: "NOTCH1",
        1956: "EGFR",
        29126: "CD274",
    }
    rna_map: dict[str, dict[str, float]] = {pid: {} for pid in patient_ids}
    for row in data["mrna_zscores"]:
        pid = str(row["patientId"])
        sym = entrez_to_sym.get(int(row["entrezGeneId"]))
        val = row.get("value")
        if pid in rna_map and sym is not None and val is not None:
            rna_map[pid][sym] = float(val)

    # Keep patients with valid follow-up time > 0 and binary vital status
    cohort_pids: list[str] = []
    os_months: list[float] = []
    os_events: list[int] = []
    for pid in patient_ids:
        cm = clin_map[pid]
        raw_t = cm.get("OS_MONTHS")
        raw_e = cm.get("OS_STATUS")
        if not raw_t or not raw_e or raw_t in {"NA", "[Not Available]"}:
            continue
        t_val = float(raw_t)
        if t_val <= 0.0:
            continue
        ev = 1 if raw_e.startswith("1:") else 0
        cohort_pids.append(pid)
        os_months.append(t_val)
        os_events.append(ev)

    sample_ids = tuple(f"HNSC_{i:03d}" for i in range(len(cohort_pids)))
    anon_pids = tuple(f"PAT_{i:03d}" for i in range(len(cohort_pids)))

    def _flt(val: str | None) -> float:
        if val is None or val in {"NA", "[Not Available]", "[Discrepancy]"}:
            return float("nan")
        try:
            return float(val)
        except ValueError:
            return float("nan")

    clin_arr = np.array(
        [
            [
                _flt(clin_map[pid].get("AGE")),
                1.0
                if clin_map[pid].get("SEX") == "Male"
                else (0.0 if clin_map[pid].get("SEX") == "Female" else float("nan")),
                _flt(clin_map[pid].get("DFS_MONTHS")),
            ]
            for pid in cohort_pids
        ],
        dtype=np.float64,
    )
    mut_genes = ("TP53", "CDKN2A", "PIK3CA", "NOTCH1")
    mut_arr = np.array(
        [[1.0 if mut_counts[pid].get(g, 0) > 0 else 0.0 for g in mut_genes] for pid in cohort_pids],
        dtype=np.float64,
    )
    rna_genes = ("EGFR", "CD274", "TP53", "CDKN2A")
    rna_arr = np.array(
        [[rna_map[pid].get(g, float("nan")) for g in rna_genes] for pid in cohort_pids],
        dtype=np.float64,
    )

    clin_tbl = FeatureTable(
        "clinical", sample_ids, anon_pids, ("age", "is_male", "dfs_months"), clin_arr
    )
    mut_tbl = FeatureTable("mutations", sample_ids, anon_pids, mut_genes, mut_arr)
    rna_tbl = FeatureTable("transcriptomics", sample_ids, anon_pids, rna_genes, rna_arr)

    records = [
        CaseRecord(case_id=sid, patient_id=pid, label=int(ev))
        for sid, pid, ev in zip(sample_ids, anon_pids, os_events, strict=True)
    ]
    split = group_split_cases(
        records, train_fraction=0.6, val_fraction=0.2, test_fraction=0.2, seed=42
    )
    train_ids = {rec.case_id for rec in split.train}
    test_ids = {rec.case_id for rec in split.test}
    train_idx = [i for i, sid in enumerate(sample_ids) if sid in train_ids]
    test_idx = [i for i, sid in enumerate(sample_ids) if sid in test_ids]

    clin_std, _, _ = clin_tbl.standardize(fit_indices=train_idx)
    rna_std, _, _ = rna_tbl.standardize(fit_indices=train_idx)

    # Fit pure-NumPy ridge prognostic regressor on training cohort (NaN -> 0 after std)
    x_all = np.column_stack(
        [
            np.nan_to_num(clin_std.values, nan=0.0),
            mut_tbl.values,
            np.nan_to_num(rna_std.values, nan=0.0),
        ]
    )
    x_tr = x_all[train_idx]
    y_tr = np.array([1.0 if os_events[i] == 1 and os_months[i] <= 24.0 else 0.0 for i in train_idx])
    w = np.linalg.solve(
        x_tr.T @ x_tr + 10.0 * np.eye(x_all.shape[1]), x_tr.T @ (y_tr - y_tr.mean())
    )
    risk_scores = x_all @ w

    t_te = np.array([os_months[i] for i in test_idx], dtype=np.float64)
    e_te = np.array([os_events[i] for i in test_idx], dtype=np.int64)
    r_te = risk_scores[test_idx]
    s12_te = 1.0 / (1.0 + np.exp(r_te - 0.5))
    s24_te = 1.0 / (1.0 + np.exp(r_te))

    surv = evaluate_survival(
        t_te, e_te, r_te, survival_probs_by_horizon={12.0: s12_te, 24.0: s24_te}
    )
    known_24 = ((t_te <= 24.0) & (e_te == 1)) | (t_te > 24.0)
    y_24 = ((t_te[known_24] <= 24.0) & (e_te[known_24] == 1)).astype(np.int64)
    clf = evaluate_classification(y_24, 1.0 - s24_te[known_24], threshold=0.5)

    # Cohort aggregation across clinical subgroups (present vs missing RNA)
    cohort_recs = [
        CaseMetricRecord(
            case_ref=CaseRef(case_id=sample_ids[i]),
            patient_id=anon_pids[i],
            metrics={"risk_score": float(risk_scores[i])},
            subgroup="has_rna" if rna_map.get(pid) else "missing_rna",
        )
        for i, pid in enumerate(cohort_pids)
    ]
    cohort_res = aggregate_cohort_metrics(cohort_recs, n_bootstrap=200, seed=42)

    # Demonstrate MultimodalCase & ablation on one real patient with missing RNA and one with RNA
    idx_with_rna = next(i for i, pid in enumerate(cohort_pids) if rna_map[pid])
    idx_no_rna = next((i for i, pid in enumerate(cohort_pids) if not rna_map[pid]), idx_with_rna)

    def _make_case(idx: int) -> MultimodalCase:
        sid = sample_ids[idx]
        tables: dict[str, FeatureTable] = {
            "clinical": clin_std.subset_samples((sid,)),
            "mutations": mut_tbl.subset_samples((sid,)),
        }
        if rna_map[cohort_pids[idx]]:
            tables["transcriptomics"] = rna_std.subset_samples((sid,))
        return MultimodalCase(
            case=CaseRef(case_id=sid),
            expected_modalities=("clinical", "mutations", "transcriptomics"),
            tables=tables,
        )

    def _fusion_predict(mc: MultimodalCase) -> float:
        score = 0.0
        if mc.has_modality("clinical"):
            score += float(np.nan_to_num(mc.tables["clinical"].values[0], nan=0.0) @ w[:3])
        if mc.has_modality("mutations"):
            score += float(mc.tables["mutations"].values[0] @ w[3:7])
        if mc.has_modality("transcriptomics"):
            score += float(np.nan_to_num(mc.tables["transcriptomics"].values[0], nan=0.0) @ w[7:])
        return score

    ab_full = run_modality_ablation(_make_case(idx_with_rna), _fusion_predict)
    ab_miss = run_modality_ablation(_make_case(idx_no_rna), _fusion_predict)

    print(
        f"Study={data['study_id']} usable_patients={len(cohort_pids)}/{data['n_patients']} "
        f"(split train={len(train_idx)} test={len(test_idx)}) events={sum(os_events)}"
    )
    print(f"  Clinical missingness={clin_tbl.missing_fraction_by_feature()}")
    print(f"  RNA missingness={rna_tbl.missing_fraction_by_feature()}")
    print(
        f"  Held-out Survival C-index={surv.c_index} comparable={surv.n_comparable_pairs} "
        f"IPCW_Brier@12m={surv.ipcw_brier_by_horizon.get(12.0)} "
        f"@24m={surv.ipcw_brier_by_horizon.get(24.0)}"
    )
    print(f"  Held-out 24m Binary (n={clf.n_samples}) AUROC={clf.auroc} AUPRC={clf.auprc}")
    print(
        f"  Cohort risk_score mean={cohort_res.overall['risk_score'].mean:.4f} "
        f"subgroups={sorted(cohort_res.by_subgroup.keys())}"
    )
    ab_full_summary = [
        (e.modality, e.status, round(e.delta, 4) if e.delta is not None else None)
        for e in ab_full.entries
    ]
    ab_miss_summary = [
        (e.modality, e.status, round(e.delta, 4) if e.delta is not None else None)
        for e in ab_miss.entries
    ]
    print(f"  Ablation (full patient): {ab_full_summary}")
    print(f"  Ablation (missing RNA patient): {ab_miss_summary}")

    # Validate ScikitLearnModelAdapter on real 120-patient multi-omic FeatureTable (with real NaNs)
    sk_impute = importlib.import_module("sklearn.impute")
    sk_linear = importlib.import_module("sklearn.linear_model")
    sk_pipe = importlib.import_module("sklearn.pipeline")

    multi_names = (
        tuple(f"clin.{f}" for f in clin_std.feature_names)
        + tuple(f"mut.{g}" for g in mut_tbl.feature_names)
        + tuple(f"rna.{g}" for g in rna_std.feature_names)
    )
    multi_vals = np.column_stack([clin_std.values, mut_tbl.values, rna_std.values])
    multi_tbl = FeatureTable(
        modality="multiomic",
        sample_ids=sample_ids,
        patient_ids=anon_pids,
        feature_names=multi_names,
        values=multi_vals,
    )
    train_known = [
        i
        for i in train_idx
        if ((os_months[i] <= 24.0 and os_events[i] == 1) or os_months[i] > 24.0)
    ]
    x_sk_tr = multi_tbl.values[train_known]
    y_sk_tr = np.array(
        [1 if (os_months[i] <= 24.0 and os_events[i] == 1) else 0 for i in train_known],
        dtype=np.int64,
    )
    pipe = sk_pipe.make_pipeline(
        sk_impute.SimpleImputer(strategy="median"),
        sk_linear.LogisticRegression(C=0.5, max_iter=500),
    ).fit(x_sk_tr, y_sk_tr)
    sk_adapter = ScikitLearnModelAdapter(
        pipe,
        name="hnsc-multiomic-lr",
        task=ModelTask.CLASSIFICATION,
        feature_names=multi_names,
    )
    test_known_sids = tuple(
        sample_ids[i]
        for i in test_idx
        if ((os_months[i] <= 24.0 and os_events[i] == 1) or os_months[i] > 24.0)
    )
    te_multi_tbl = multi_tbl.subset_samples(test_known_sids)
    sk_bundle = sk_adapter.predict(te_multi_tbl, case_ref=CaseRef(case_id="HNSC-TEST"))
    sk_diff = float(
        np.max(np.abs(sk_bundle.probabilities["output"] - pipe.predict_proba(te_multi_tbl.values)))
    )
    try:
        sk_adapter.predict(te_multi_tbl.select_features(tuple(reversed(multi_names))))
        perm_rejected = False
    except ContractViolationError:
        perm_rejected = True
    try:
        sk_adapter.inspect(te_multi_tbl, ("logisticregression",))
        sk_cap_rejected = False
    except CapabilityError:
        sk_cap_rejected = True

    sk_pos = sk_bundle.probabilities["output"][:, 1]
    sk_clf = evaluate_classification(y_24, sk_pos, threshold=0.5, probabilities_calibrated=True)
    sk_cal = calibration_metrics(sk_pos, y_24, n_bins=5)
    print(
        f"  ScikitLearnAdapter (n={sk_clf.n_samples}) parity_diff={sk_diff:.2e} "
        f"AUROC={sk_clf.auroc:.3f} AUPRC={sk_clf.auprc:.3f} Brier={sk_cal.brier_score:.3f} "
        f"perm_rejected={perm_rejected} inspect_rejected={sk_cap_rejected}"
    )

    # Validate v0.5 representation geometry, discovery, external validation & extraction audit
    ref_pca = fit_reference_pca(x_all[train_idx], n_components=4)
    shift_te = ref_pca.reconstruction_error(x_all[test_idx])
    cka_score = linear_cka(x_all[test_idx], x_all[test_idx, :4], debiased=True).score

    has_rna_flags = ["present" if rna_map.get(p) else "missing" for p in cohort_pids]
    disc = discover_failure_modes(
        sample_ids,
        anon_pids,
        x_all,
        np.abs(risk_scores),
        metadata_factors={"rna_assay": has_rna_flags},
        failure_quantile=0.7,
        n_clusters=2,
        n_resamples=25,
        n_permutations=100,
        seed=42,
    )
    has_rna_recs = [r for r in cohort_recs if r.subgroup == "has_rna"]
    miss_rna_recs = [r for r in cohort_recs if r.subgroup == "missing_rna"]
    ext_rep = evaluate_external_validation(
        has_rna_recs,
        {"missing_rna_cohort": miss_rna_recs or has_rna_recs},
        reference_site_name="has_rna",
        n_bootstrap=150,
        seed=42,
    )
    doc = ClinicalDocument(
        doc_id="HNSC-NOTE-01",
        text="Pathology: Oral cavity SCC, HPV p16 negative, margin 3 mm.",
        case=CaseRef(case_id="HNSC-NLP-01"),
    )
    q = "HPV p16 negative"
    rec_nlp = ExtractionRecord(
        case=CaseRef(case_id="HNSC-NLP-01"),
        model_name="v05-audit-demo",
        claims=(
            ExtractedClaim(
                field_name="hpv_status",
                value="negative",
                evidence=(
                    EvidenceSpan(
                        doc_id="HNSC-NOTE-01",
                        start=doc.text.index(q),
                        end=doc.text.index(q) + len(q),
                        quoted_text=q,
                    ),
                ),
            ),
        ),
    )
    audit = evaluate_structured_extraction(
        [rec_nlp], {"HNSC-NLP-01": {"hpv_status": "negative"}}, {"HNSC-NOTE-01": doc}
    )
    delta_r = ext_rep.comparisons["missing_rna_cohort"]["risk_score"].delta_mean
    print(
        f"  v0.5 TCGA checks: PCA_shift_mean={float(np.mean(shift_te)):.3f} "
        f"debiased_CKA={cka_score:.3f} discovery_ARI={disc.mean_bootstrap_ari:.3f} "
        f"ext_delta={delta_r:+.3f} nlp_grounded={audit.evidence_grounding_rate:.2f}"
    )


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

    _validate_imaging_case("pancreatic_ct_rt", pancreatic_dir, verify_nifti_roundtrip=True)
    _validate_imaging_case("vestibular_mr_rt", vestibular_dir, expect_ct_error=True)
    _, nsclc_aligned = _validate_imaging_case("nsclc_ct_seg", nsclc_dir)
    if nsclc_aligned is not None:
        _validate_pytorch_eval_and_analysis_on_real_ct(nsclc_aligned)
    _validate_cbioportal_multiomics(cbio_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
