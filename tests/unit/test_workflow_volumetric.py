# SPDX-License-Identifier: Apache-2.0
"""Parity, laziness, bridge, edge-case, and reference tests for ADR-0032 PR 2."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import pynumbra
from fixtures.rt import (
    build_synthetic_rtdose,
    build_synthetic_rtstruct,
    rect_contour_lps,
    save_rt_dataset,
)
from pynumbra.analysis.interventions import (
    perturb_mask_mm,
    summarize_feature_perturbation_stability,
)
from pynumbra.core.geometry import SpatialGeometry
from pynumbra.core.identity import CaseRef
from pynumbra.core.image import SpatialImage, crop_to_mask_mm, normalize_intensity
from pynumbra.core.radiomics import build_radiomics_feature_table, extract_multimodal_radiomics
from pynumbra.core.resampling import resample_image
from pynumbra.core.tabular import FeatureTable, MultimodalCase
from pynumbra.errors import ContractViolationError, InputError
from pynumbra.imaging.ct import load_ct_series
from pynumbra.imaging.pipeline import AlignedRTVolume, align_rt_case
from pynumbra.imaging.rt import load_rtdose, load_rtstruct
from pynumbra.imaging.synthetic import SyntheticCTSpec, write_synthetic_ct_series
from pynumbra.workflow import (
    AuditBundle,
    AuditWorkflow,
    CohortDataset,
    RadiomicsStudyResult,
    VolumetricCohort,
)


def _make_geom(
    shape: tuple[int, int, int] = (10, 18, 18),
    spacing: tuple[float, float, float] = (2.0, 1.0, 1.0),
    origin: tuple[float, float, float] = (-10.0, 5.0, 20.0),
) -> SpatialGeometry:
    affine = np.diag([spacing[0], spacing[1], spacing[2], 1.0]).astype(np.float64)
    affine[:3, 3] = origin
    return SpatialGeometry(
        shape=shape,
        affine=affine,
        axes=("slice", "row", "column"),
        coordinate_system="LPS",
    )


def _make_case(
    case_id: str,
    *,
    seed: int,
    site_offset: float = 0.0,
    shape: tuple[int, int, int] = (10, 18, 18),
    spacing: tuple[float, float, float] = (2.0, 1.0, 1.0),
    include_table: bool = False,
) -> MultimodalCase:
    rng = np.random.default_rng(seed)
    geom = _make_geom(shape=shape, spacing=spacing)
    kk, jj, ii = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    arr_a = (
        50.0
        + 12.0 * kk
        + 3.5 * jj
        - 1.5 * ii
        + site_offset
        + rng.normal(0.0, 4.0, size=shape).astype(np.float32)
    ).astype(np.float32)
    arr_b = (
        10.0
        + 2.0 * np.sin(0.6 * jj)
        + 4.0 * np.cos(0.4 * ii)
        + 0.3 * site_offset
        + rng.normal(0.0, 1.5, size=shape).astype(np.float32)
    ).astype(np.float32)

    mask_a = np.zeros(shape, dtype=np.bool_)
    mask_a[2:7, 5:13, 5:13] = True
    # Slight case-dependent variation so rank correlations are well-defined.
    if seed % 2 == 0:
        mask_a[2, 5:13, 5:13] = True
    else:
        mask_a[2, 5:8, 5:8] = False

    mask_b = np.zeros(shape, dtype=np.bool_)
    mask_b[3:8, 4:10, 7:14] = True

    tables: dict[str, FeatureTable] = {}
    expected = ("mod_a", "mod_b", "ROI_A", "ROI_B")
    if include_table:
        tables["clinical"] = FeatureTable(
            modality="clinical",
            sample_ids=(case_id,),
            patient_ids=(case_id,),
            feature_names=("score_0",),
            values=np.array([[float(seed)]], dtype=np.float64),
        )
        expected = (*expected, "clinical")

    return MultimodalCase(
        case=CaseRef(case_id=case_id),
        expected_modalities=expected,
        images={
            "mod_a": SpatialImage(array=arr_a, geometry=geom, intensity_unit="HU"),
            "mod_b": SpatialImage(array=arr_b, geometry=geom, intensity_unit="signal"),
            "ROI_A": SpatialImage(array=mask_a, geometry=geom, intensity_unit="mask"),
            "ROI_B": SpatialImage(array=mask_b, geometry=geom, intensity_unit="mask"),
        },
        tables=tables,
    )


def _make_cohort_cases(n_cases: int = 8) -> tuple[list[MultimodalCase], dict[str, Any]]:
    case_ids = [f"CASE_{i:03d}" for i in range(n_cases)]
    patient_ids = [f"PAT_{i // 2:02d}" for i in range(n_cases)]
    site_ids = ["site_a" if i < n_cases // 2 else "site_b" for i in range(n_cases)]
    labels = np.array([i % 2 for i in range(n_cases)], dtype=np.int64)
    event_times = np.linspace(6.0, 48.0, n_cases, dtype=np.float64)
    event_observed = np.array([i % 3 != 0 for i in range(n_cases)], dtype=np.bool_)
    cases = [
        _make_case(
            case_ids[i],
            seed=100 + i,
            site_offset=(25.0 * (i % 2) + (15.0 if site_ids[i] == "site_b" else 0.0)),
            include_table=(i == 0),
        )
        for i in range(n_cases)
    ]
    meta = {
        "case_ids": case_ids,
        "patient_ids": patient_ids,
        "site_ids": site_ids,
        "labels": labels,
        "event_times": event_times,
        "event_observed": event_observed,
    }
    return cases, meta


def _assert_radiomics_results_equal(a: RadiomicsStudyResult, b: RadiomicsStudyResult) -> None:
    assert a.cohort.sample_ids == b.cohort.sample_ids
    assert a.cohort.patient_ids == b.cohort.patient_ids
    assert a.cohort.site_ids == b.cohort.site_ids
    assert a.cohort.table.feature_names == b.cohort.table.feature_names
    np.testing.assert_array_equal(a.cohort.table.values, b.cohort.table.values)
    assert dict(a.feature_groups) == dict(b.feature_groups)
    assert set(a.perturbed_tables.keys()) == set(b.perturbed_tables.keys())
    for name in a.perturbed_tables:
        assert a.perturbed_tables[name].feature_names == b.perturbed_tables[name].feature_names
        np.testing.assert_array_equal(
            a.perturbed_tables[name].values,
            b.perturbed_tables[name].values,
        )
    assert set(a.feature_stability.keys()) == set(b.feature_stability.keys())
    for k in a.feature_stability:
        assert a.feature_stability[k] == b.feature_stability[k]
    assert a.cohort.labels is not None
    assert b.cohort.labels is not None
    np.testing.assert_array_equal(a.cohort.labels, b.cohort.labels)
    assert a.cohort.event_times is not None
    assert b.cohort.event_times is not None
    np.testing.assert_array_equal(a.cohort.event_times, b.cohort.event_times)
    assert a.cohort.event_observed is not None
    assert b.cohort.event_observed is not None
    np.testing.assert_array_equal(a.cohort.event_observed, b.cohort.event_observed)
    assert a.findings == b.findings


def test_exports_and_immutability() -> None:
    assert pynumbra.VolumetricCohort is VolumetricCohort
    assert "VolumetricCohort" in pynumbra.__all__
    assert RadiomicsStudyResult is not None

    cases, meta = _make_cohort_cases(4)
    cohort = VolumetricCohort.from_multimodal_cases(
        cases,
        patient_ids=meta["patient_ids"],
        site_ids=meta["site_ids"],
        labels=meta["labels"],
    )
    assert len(cohort) == 4
    assert cohort.n_cases == 4
    assert cohort.is_streaming is False
    assert cohort.cases is not None
    assert cohort.labels is not None
    assert cohort.labels.flags.writeable is False
    with pytest.raises(FrozenInstanceError):
        cohort.time_unit = "days"  # type: ignore[misc]


def test_workflow_3_eager_bit_exact_parity() -> None:
    cases, meta = _make_cohort_cases(6)
    perturbations: dict[str, dict[str, Any]] = {
        "dilate_1mm": {"mode": "dilate", "radius_mm": 1.0},
        "erode_1mm": {"mode": "erode", "radius_mm": 1.0},
        "shift_1mm": {"mode": "shift", "shift_mm": (1.0, 0.0, -1.0)},
    }

    vc = VolumetricCohort.from_multimodal_cases(
        cases,
        patient_ids=meta["patient_ids"],
        site_ids=meta["site_ids"],
        labels=meta["labels"],
        event_times=meta["event_times"],
        event_observed=meta["event_observed"],
        time_unit="months",
    )
    vc_prep = vc.preprocess(
        spacing_mm=1.0,
        image_interpolation="linear",
        normalize="zscore",
        norm_mask_roi="ROI_A",
        clip_percentiles=(1.0, 99.0),
        crop_roi="ROI_A",
        margin_mm=2.0,
    )
    # Original cohort remains untouched (immutable).
    assert vc.cases is not None
    assert vc_prep.cases is not None
    assert vc.cases[0].images["mod_a"].geometry.spacing == (2.0, 1.0, 1.0)
    assert vc_prep.cases[0].images["mod_a"].geometry.spacing == (1.0, 1.0, 1.0)
    assert "clinical" in vc_prep.cases[0].tables

    rad = vc_prep.extract_radiomics(
        rois=("ROI_A", "ROI_B"),
        modalities=("mod_a", "mod_b"),
        perturbations=perturbations,
        bin_width=0.5,
        max_glcm_levels=32,
        min_voxels=8,
        deduplicate_shape=True,
        include_cross_modality_deltas=True,
        seed=7,
    )

    # Manual Tier-1/Tier-2 pipeline.
    base_records = []
    pert_records: dict[str, list[Any]] = {k: [] for k in perturbations}
    for idx, case in enumerate(cases):
        ref_geom = case.images["mod_a"].geometry.with_spacing(1.0)
        ma = resample_image(case.images["mod_a"], ref_geom, interpolation="linear")
        mb = resample_image(case.images["mod_b"], ref_geom, interpolation="linear")
        ra = resample_image(case.images["ROI_A"], ref_geom, interpolation="nearest")
        rb = resample_image(case.images["ROI_B"], ref_geom, interpolation="nearest")
        ma = normalize_intensity(ma, method="zscore", mask=ra, clip_percentiles=(1.0, 99.0))
        mb = normalize_intensity(mb, method="zscore", mask=ra, clip_percentiles=(1.0, 99.0))
        ma, ra_c = crop_to_mask_mm(ma, ra, margin_mm=2.0)
        mb, _ = crop_to_mask_mm(mb, ra, margin_mm=2.0)
        rb_c, _ = crop_to_mask_mm(rb, ra, margin_mm=2.0)

        imgs = {"mod_a": ma, "mod_b": mb}
        msks = {"ROI_A": ra_c, "ROI_B": rb_c}
        b_res = extract_multimodal_radiomics(
            imgs,
            msks,
            bin_width=0.5,
            max_glcm_levels=32,
            min_voxels=8,
            deduplicate_shape=True,
            include_cross_modality_deltas=True,
        )
        base_records.append((meta["case_ids"][idx], meta["patient_ids"][idx], b_res))

        for pname, pcfg in perturbations.items():
            if pcfg["mode"] == "shift":
                p_masks = {
                    rk: perturb_mask_mm(
                        rv, mode="shift", shift_mm=pcfg["shift_mm"], preserve_non_empty=True
                    ).perturbed_mask
                    for rk, rv in msks.items()
                }
            else:
                p_masks = {
                    rk: perturb_mask_mm(
                        rv,
                        mode=pcfg["mode"],
                        radius_mm=pcfg["radius_mm"],
                        preserve_non_empty=True,
                    ).perturbed_mask
                    for rk, rv in msks.items()
                }
            p_res = extract_multimodal_radiomics(
                imgs,
                p_masks,
                bin_width=0.5,
                max_glcm_levels=32,
                min_voxels=8,
                deduplicate_shape=True,
                include_cross_modality_deltas=True,
            )
            pert_records[pname].append((meta["case_ids"][idx], meta["patient_ids"][idx], p_res))

    m_base, m_groups = build_radiomics_feature_table(base_records)
    m_perts = {
        pname: build_radiomics_feature_table(recs)[0] for pname, recs in pert_records.items()
    }
    m_stab = summarize_feature_perturbation_stability(m_base, m_perts)

    assert rad.cohort.table.feature_names == m_base.feature_names
    np.testing.assert_array_equal(rad.cohort.table.values, m_base.values)
    assert dict(rad.feature_groups) == m_groups
    assert set(rad.perturbed_tables.keys()) == set(m_perts.keys())
    for pname in m_perts:
        assert rad.perturbed_tables[pname].feature_names == m_perts[pname].feature_names
        np.testing.assert_array_equal(rad.perturbed_tables[pname].values, m_perts[pname].values)
    assert dict(rad.feature_stability) == m_stab
    assert isinstance(rad.cohort, CohortDataset)
    assert rad.cohort.site_ids == tuple(meta["site_ids"])
    assert rad.cohort.time_unit == "months"
    with pytest.raises(TypeError):
        rad.perturbed_tables["new"] = m_base  # type: ignore[index]


def test_streaming_parity_and_laziness_proof() -> None:
    cases, meta = _make_cohort_cases(6)
    by_id = {c.case.case_id: c for c in cases}
    call_log: list[str] = []

    def loader(cid: str) -> MultimodalCase:
        call_log.append(cid)
        return by_id[cid]

    eager_res = (
        VolumetricCohort.from_multimodal_cases(
            cases,
            patient_ids=meta["patient_ids"],
            site_ids=meta["site_ids"],
            labels=meta["labels"],
            event_times=meta["event_times"],
            event_observed=meta["event_observed"],
        )
        .preprocess(spacing_mm=1.0, normalize="zscore", norm_mask_roi="ROI_A")
        .preprocess(crop_roi="ROI_A", margin_mm=1.0)
        .extract_radiomics(
            perturbations=[("dilate", 1.0), ("erode", 1.0), ("shift", (1.0, 0.0, 0.0))],
            bin_width=0.5,
            min_voxels=8,
        )
    )

    stream = VolumetricCohort.from_case_loader(
        meta["case_ids"],
        loader,
        patient_ids=meta["patient_ids"],
        site_ids=meta["site_ids"],
        labels=meta["labels"],
        event_times=meta["event_times"],
        event_observed=meta["event_observed"],
    )
    assert stream.is_streaming is True
    assert stream.cases is None
    assert call_log == []

    stream_p1 = stream.preprocess(spacing_mm=1.0, normalize="zscore", norm_mask_roi="ROI_A")
    stream_p2 = stream_p1.preprocess(crop_roi="ROI_A", margin_mm=1.0)
    assert call_log == []

    stream_res = stream_p2.extract_radiomics(
        perturbations=[("dilate", 1.0), ("erode", 1.0), ("shift", (1.0, 0.0, 0.0))],
        bin_width=0.5,
        min_voxels=8,
    )
    assert call_log == meta["case_ids"]
    _assert_radiomics_results_equal(eager_res, stream_res)

    # Confirm iter_cases yields lazily one item at a time.
    call_log.clear()
    it = stream_p2.iter_cases()
    assert call_log == []
    first = next(it)
    assert first.case.case_id == meta["case_ids"][0]
    assert call_log == [meta["case_ids"][0]]


def test_from_aligned_volumes_and_aligned_rt_case_bridge(tmp_path: Path) -> None:
    geom = _make_geom(shape=(8, 12, 12), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    arr = np.linspace(0.0, 100.0, int(np.prod(geom.shape)), dtype=np.float32).reshape(geom.shape)
    dose_arr = np.full(geom.shape, 50.0, dtype=np.float32)
    mask_arr = np.zeros(geom.shape, dtype=np.bool_)
    mask_arr[2:6, 3:8, 3:8] = True
    ref_img = SpatialImage(array=arr, geometry=geom, intensity_unit="signal")
    dose_img = SpatialImage(array=dose_arr, geometry=geom, intensity_unit="Gy")
    mask_img = SpatialImage(array=mask_arr, geometry=geom, intensity_unit="mask")

    vol = AlignedRTVolume(
        reference=ref_img,
        modality="mod_x",
        masks={"TARGET": mask_img},
        dose=dose_img,
        dvhs={},
        findings=(),
    )

    c_map = VolumetricCohort.from_aligned_volumes(
        {"V_01": vol, "V_02": vol},
        include_dose=True,
        site_ids=("site_a", "site_b"),
    )
    assert c_map.case_ids == ("V_01", "V_02")
    assert c_map.cases is not None
    assert "mod_x" in c_map.cases[0].images
    assert "dose" in c_map.cases[0].images
    assert "TARGET" in c_map.cases[0].images

    c_seq = VolumetricCohort.from_aligned_volumes([vol, vol], include_dose=False)
    assert c_seq.case_ids == ("CASE_0000", "CASE_0001")
    assert c_seq.cases is not None
    assert "dose" not in c_seq.cases[0].images

    c_seq_named = VolumetricCohort.from_aligned_volumes([vol, vol], case_ids=("A1", "A2"))
    assert c_seq_named.case_ids == ("A1", "A2")

    c_2t = VolumetricCohort.from_aligned_volumes([("T1", vol), ("T2", vol)])
    assert c_2t.case_ids == ("T1", "T2")

    c_3t = VolumetricCohort.from_aligned_volumes([("T1", "P1", vol), ("T2", "P1", vol)])
    assert c_3t.case_ids == ("T1", "T2")
    assert c_3t.patient_ids == ("P1", "P1")

    # Real AlignedRTCase bridge from synthetic CT + RTSTRUCT + RTDOSE.
    ct_dir = tmp_path / "ct"
    write_synthetic_ct_series(
        ct_dir,
        spec=SyntheticCTSpec(
            shape=(8, 12, 12),
            pixel_spacing=(1.0, 1.0),
            slice_spacing=1.0,
            origin=(0.0, 0.0, 0.0),
        ),
    )
    ct = load_ct_series(ct_dir)
    for_uid = ct.image.geometry.frame_of_reference_uid
    assert for_uid is not None
    polys = [rect_contour_lps(ct.image.geometry, k, (2.5, 8.5), (2.5, 8.5)) for k in range(2, 6)]
    rtstruct = load_rtstruct(
        save_rt_dataset(
            build_synthetic_rtstruct([(1, "ROI_CT", "PTV", polys)], frame_of_reference_uid=for_uid),
            tmp_path / "rtstruct.dcm",
        )
    )
    rtdose = load_rtdose(
        save_rt_dataset(
            build_synthetic_rtdose(
                np.full((4, 6, 6), 40.0, dtype=np.float64),
                pixel_spacing=(2.0, 2.0),
                slice_spacing=2.0,
                origin=(0.0, 0.0, 0.0),
                frame_of_reference_uid=for_uid,
            ),
            tmp_path / "rtdose.dcm",
        )
    )
    aligned_rt = align_rt_case(ct, rtstruct=rtstruct, rtdose=rtdose)
    rt_cohort = VolumetricCohort.from_aligned_volumes({"RT_01": aligned_rt}, include_dose=True)
    assert rt_cohort.cases is not None
    assert "ct" in rt_cohort.cases[0].images
    assert "dose" in rt_cohort.cases[0].images
    assert "ROI_CT" in rt_cohort.cases[0].images
    assert any(f.code == "rtdose_resampled_to_ct_grid" for f in rt_cohort.findings)
    rad = rt_cohort.extract_radiomics(bin_width=10.0)
    assert rad.cohort.table.n_samples == 1
    assert rad.cohort.table.n_features > 0


def test_end_to_end_handoff_to_audit_workflow_and_bundle(tmp_path: Path) -> None:
    cases, meta = _make_cohort_cases(12)
    rad = (
        VolumetricCohort.from_multimodal_cases(
            cases,
            patient_ids=meta["patient_ids"],
            site_ids=meta["site_ids"],
            labels=meta["labels"],
        )
        .preprocess(spacing_mm=1.0, normalize="zscore", norm_mask_roi="ROI_A")
        .extract_radiomics(
            perturbations={"dilate_1mm": {"mode": "dilate", "radius_mm": 1.0}},
            bin_width=0.5,
            min_voxels=8,
        )
    )
    plan = rad.cohort.cv_plan(strategy="leave_site_out")
    oof_scores = np.where(meta["labels"] == 1, 0.78, 0.22).astype(np.float64)
    bundle = (
        AuditWorkflow(rad.cohort, plan=plan, seed=0, workflow_name="volumetric_e2e")
        .audit_cohort()
        .audit_signals(
            feature_groups=rad.feature_groups,
            perturbation_stability=rad.feature_stability,
            min_site_samples=4,
            min_stratum_samples=2,
            n_bootstrap=50,
        )
        .evaluate_classification(scores=oof_scores, min_site_samples=4, n_bootstrap=50)
        .compile(report_id="vol_e2e", title="Volumetric E2E Audit", run_id="vol_run_01")
    )
    assert isinstance(bundle, AuditBundle)
    assert bundle.cohort_audit is not None
    assert bundle.signal_audit is not None
    assert bundle.classification is not None
    assert bundle.table1(small_cell_k=0).rows
    assert bundle.table2(small_cell_k=0).rows
    pub = bundle.publish(tmp_path / "bundle", small_cell_k=0, skip_figures=True)
    assert pub.manifest_path.exists()


def test_empty_mask_after_resampling_finding_eager_and_streaming() -> None:
    geom = _make_geom(shape=(12, 12, 12), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    arr = np.linspace(0.0, 50.0, 12 * 12 * 12, dtype=np.float32).reshape((12, 12, 12))
    tiny_mask = np.zeros((12, 12, 12), dtype=np.bool_)
    tiny_mask[3, 3, 3] = True
    full_mask = np.zeros((12, 12, 12), dtype=np.bool_)
    full_mask[0:11, 0:11, 0:11] = True

    case = MultimodalCase(
        case=CaseRef(case_id="C_TINY"),
        expected_modalities=("mod_a", "ROI_TINY", "ROI_MAIN"),
        images={
            "mod_a": SpatialImage(array=arr, geometry=geom, intensity_unit="signal"),
            "ROI_TINY": SpatialImage(array=tiny_mask, geometry=geom, intensity_unit="mask"),
            "ROI_MAIN": SpatialImage(array=full_mask, geometry=geom, intensity_unit="mask"),
        },
    )

    # Coarsening to 5 mm with origin-anchored grid skips voxel (3, 3, 3).
    eager_p = VolumetricCohort.from_multimodal_cases([case]).preprocess(spacing_mm=5.0)
    assert any(f.code == "empty_mask_after_resampling" for f in eager_p.findings)
    assert any(f.severity == "warning" for f in eager_p.findings)

    stream_p = VolumetricCohort.from_case_loader(["C_TINY"], lambda _cid: case).preprocess(
        spacing_mm=5.0
    )
    assert not any(f.code == "empty_mask_after_resampling" for f in stream_p.findings)
    stream_rad = stream_p.extract_radiomics(min_voxels=2)
    assert any(f.code == "empty_mask_after_resampling" for f in stream_rad.findings)


def test_perturb_drops_roi_and_normalization_modes() -> None:
    geom = _make_geom(shape=(8, 12, 12), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    cases: list[MultimodalCase] = []
    for idx in range(4):
        arr = np.linspace(0.0, 100.0 + idx * 10.0, 8 * 12 * 12, dtype=np.float32).reshape(
            (8, 12, 12)
        )
        main = np.zeros((8, 12, 12), dtype=np.bool_)
        main[1:7, 2:10, 2:10] = True
        thin = np.zeros((8, 12, 12), dtype=np.bool_)
        # 2x2x2 = 8 voxels, erodes down to 0 -> preserve_non_empty=False skips it.
        thin[3:5, 3:5, 3:5] = True
        cases.append(
            MultimodalCase(
                case=CaseRef(case_id=f"P_{idx}"),
                expected_modalities=("mod_a", "MAIN", "THIN"),
                images={
                    "mod_a": SpatialImage(array=arr, geometry=geom, intensity_unit="HU"),
                    "MAIN": SpatialImage(array=main, geometry=geom, intensity_unit="mask"),
                    "THIN": SpatialImage(array=thin, geometry=geom, intensity_unit="mask"),
                },
            )
        )

    vc = VolumetricCohort.from_multimodal_cases(cases)
    rad_partial = vc.preprocess(
        normalize="minmax",
        norm_mask_roi="MAIN",
        window=(10.0, 90.0),
        zero_outside_mask=True,
    ).extract_radiomics(
        perturbations={
            "erode_drop": {"mode": "erode", "radius_mm": 2.0, "preserve_non_empty": False}
        },
        deduplicate_shape=False,
        min_voxels=4,
    )
    assert any(f.code == "perturbed_features_aligned_with_nan" for f in rad_partial.findings)
    assert (
        rad_partial.perturbed_tables["erode_drop"].feature_names
        == rad_partial.cohort.table.feature_names
    )

    # All-empty perturbation under only THIN ROI hits full-NaN alignment branch.
    rad_all_nan = vc.preprocess(normalize="window_clip", window=(5.0, 95.0)).extract_radiomics(
        rois=("THIN",),
        perturbations={
            "erode_all": {"mode": "erode", "radius_mm": 2.0, "preserve_non_empty": False}
        },
        min_voxels=4,
    )
    assert np.all(np.isnan(rad_all_nan.perturbed_tables["erode_all"].values))
    assert any(f.code == "perturbed_features_aligned_with_nan" for f in rad_all_nan.findings)


def test_sanitize_ids_and_patient_id_fallback() -> None:
    cases, _ = _make_cohort_cases(2)
    vc_default = VolumetricCohort.from_multimodal_cases(cases)
    assert any(f.code == "patient_id_defaulted_to_case_id" for f in vc_default.findings)

    # Strict validation rejects dirty site_ids by default.
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(cases, site_ids=("Site A!", "Site B?"))

    vc_san = VolumetricCohort.from_multimodal_cases(
        cases,
        patient_ids=("Pat 1", "Pat 2"),
        site_ids=("Site A!", "Site B?"),
        sanitize_ids=True,
    )
    assert vc_san.site_ids == ("Site_A", "Site_B")
    assert any(f.code == "cohort_identifiers_sanitized" for f in vc_san.findings)

    # Streaming preserves original raw loader keys while exposing sanitized case_ids.
    called_keys: list[str] = []
    raw_by_key = {"Case Alpha!": cases[0], "Case Beta?": cases[1]}

    def dirty_loader(raw_key: str) -> MultimodalCase:
        called_keys.append(raw_key)
        return raw_by_key[raw_key]

    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_case_loader(["Case Alpha!", "Case Beta?"], dirty_loader)

    s_san = VolumetricCohort.from_case_loader(
        ["Case Alpha!", "Case Beta?"],
        dirty_loader,
        sanitize_ids=True,
    )
    assert s_san.case_ids == ("Case_Alpha", "Case_Beta")
    loaded = list(s_san.iter_cases())
    assert called_keys == ["Case Alpha!", "Case Beta?"]
    assert [c.case.case_id for c in loaded] == ["Case_Alpha", "Case_Beta"]


def test_validation_and_negative_paths() -> None:
    cases, meta = _make_cohort_cases(3)
    vc = VolumetricCohort.from_multimodal_cases(
        cases,
        patient_ids=meta["patient_ids"],
        site_ids=meta["site_ids"],
        labels=meta["labels"],
    )

    # Unknown ROI / modality errors raise InputError (never KeyError).
    with pytest.raises(InputError, match="norm_mask_roi"):
        vc.preprocess(normalize="zscore", norm_mask_roi="NO_SUCH_ROI")
    with pytest.raises(InputError, match="crop_roi"):
        vc.preprocess(crop_roi="NO_SUCH_ROI")
    with pytest.raises(InputError, match="ROI"):
        vc.extract_radiomics(rois=("NO_SUCH_ROI",))
    with pytest.raises(InputError, match="modality"):
        vc.extract_radiomics(modalities=("NO_SUCH_MOD",))

    # Mismatched sequence lengths & unpaired survival vectors.
    with pytest.raises(ContractViolationError, match="patient_ids"):
        VolumetricCohort.from_multimodal_cases(cases, patient_ids=("P1",))
    with pytest.raises(ContractViolationError, match="site_ids"):
        VolumetricCohort.from_multimodal_cases(cases, site_ids=("site_a",))
    with pytest.raises(ContractViolationError, match="labels"):
        VolumetricCohort.from_multimodal_cases(cases, labels=[0, 1])
    with pytest.raises(ContractViolationError, match="together"):
        VolumetricCohort.from_multimodal_cases(cases, event_times=[1.0, 2.0, 3.0])
    with pytest.raises(ContractViolationError, match="Survival array"):
        VolumetricCohort.from_multimodal_cases(cases, event_times=[1.0, 2.0], event_observed=[1, 0])
    with pytest.raises(ContractViolationError, match="time_unit"):
        VolumetricCohort.from_multimodal_cases(cases, time_unit=" ")

    # Constructor input guards.
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases([])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases("bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(["bad"])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases([cases[0], cases[0]])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(cases, sanitize_ids="yes")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_case_loader(["C1"], "not_callable")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_case_loader("C1", lambda _k: cases[0])  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_case_loader([""], lambda _k: cases[0])

    # Preprocess parameter guards.
    with pytest.raises(ContractViolationError):
        vc.preprocess(spacing_mm=-1.0)
    with pytest.raises(ContractViolationError):
        vc.preprocess(shape_rounding="floor")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        vc.preprocess(image_interpolation="cubic")  # type: ignore[arg-type]
    with pytest.raises(InputError):
        vc.preprocess(normalize="bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        vc.preprocess(zero_outside_mask=1)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        vc.preprocess(norm_mask_roi="ROI_A")
    with pytest.raises(InputError):
        vc.preprocess(margin_mm=-1.0)
    with pytest.raises(InputError):
        vc.preprocess(margin_mm=(1.0, 2.0))
    with pytest.raises(InputError):
        vc.preprocess(margin_mm=True)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        vc.preprocess(normalize="zscore", clip_percentiles=(90.0, 10.0))
    with pytest.raises(InputError):
        vc.preprocess(normalize="zscore", window=(50.0, 10.0))
    with pytest.raises(ContractViolationError):
        vc.preprocess(normalize="zscore", norm_mask_roi=" ")
    with pytest.raises(ContractViolationError):
        vc.preprocess(crop_roi=" ")

    # Radiomics & perturbation guards.
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(bin_width=0.0)
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(max_glcm_levels=1)
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(min_voxels=1)
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(deduplicate_shape="yes")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(include_cross_modality_deltas=1)  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(seed=-1)
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"p": {"mode": "warp"}})
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"p": {"mode": "dilate", "shift_mm": (1, 0, 0)}})
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"p": {"mode": "shift"}})
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"p": {"mode": "shift", "radius_mm": 1.0}})
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"p": {"mode": "dilate", "extra": 1}})
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(perturbations={"p": {"mode": "dilate", "preserve_non_empty": 1}})
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(perturbations=[("dilate", 1.0), ("dilate", 1.0)])
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(perturbations="bad")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(rois="ROI_A")  # type: ignore[arg-type]
    with pytest.raises(InputError):
        vc.extract_radiomics(rois=[])
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(rois=("ROI_A", "ROI_A"))

    # Inconsistent mask contract & bad loader outputs.
    bad_geom = _make_geom(shape=(4, 4, 4), spacing=(1.0, 1.0, 1.0))
    bad_case = MultimodalCase(
        case=CaseRef(case_id="BAD_M"),
        expected_modalities=("bad_mask",),
        images={
            "bad_mask": SpatialImage(
                array=np.ones((4, 4, 4), dtype=np.float32),
                geometry=bad_geom,
                intensity_unit="mask",
            )
        },
    )
    with pytest.raises(ContractViolationError, match="mask contract"):
        VolumetricCohort.from_multimodal_cases([bad_case])

    bad_loader_type = VolumetricCohort.from_case_loader(["CASE_000"], lambda _k: "oops")  # type: ignore[arg-type,return-value]
    with pytest.raises(ContractViolationError, match="MultimodalCase"):
        list(bad_loader_type.iter_cases())

    mismatch_loader = VolumetricCohort.from_case_loader(["WRONG_ID"], lambda _k: cases[0])
    with pytest.raises(ContractViolationError, match="does not match"):
        list(mismatch_loader.iter_cases())

    # from_aligned_volumes guards.
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes({})
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes("bad")  # type: ignore[arg-type]
    geom_s = _make_geom(shape=(4, 4, 4), spacing=(1.0, 1.0, 1.0))
    img_s = SpatialImage(
        array=np.ones((4, 4, 4), dtype=np.float32), geometry=geom_s, intensity_unit="signal"
    )
    vol_s = AlignedRTVolume(
        reference=img_s, modality="mod_x", masks={}, dose=img_s, dvhs={}, findings=()
    )
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes({"A": vol_s}, case_ids=["A"])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([("A", vol_s)], case_ids=["A"])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([("A", "P", vol_s)], patient_ids=["P"])
    vol_collide = AlignedRTVolume(
        reference=img_s,
        modality="ROI",
        masks={
            "ROI": SpatialImage(
                array=np.ones((4, 4, 4), dtype=np.bool_), geometry=geom_s, intensity_unit="mask"
            )
        },
        dose=None,
        dvhs={},
        findings=(),
    )
    with pytest.raises(ContractViolationError, match="collides"):
        VolumetricCohort.from_aligned_volumes({"A": vol_collide})


def test_optional_simpleitk_isotropic_resampling_cross_check() -> None:
    sitk = pytest.importorskip("SimpleITK")

    src_geom = _make_geom(shape=(5, 6, 7), spacing=(2.0, 2.0, 2.0), origin=(0.0, 0.0, 0.0))
    kk, jj, ii = np.meshgrid(
        np.arange(5, dtype=np.float32),
        np.arange(6, dtype=np.float32),
        np.arange(7, dtype=np.float32),
        indexing="ij",
    )
    src_arr = (3.0 * kk + 2.0 * jj + ii).astype(np.float32)
    mask_arr = np.zeros((5, 6, 7), dtype=np.bool_)
    mask_arr[1:4, 1:5, 1:6] = True

    case = MultimodalCase(
        case=CaseRef(case_id="SITK_01"),
        expected_modalities=("mod_a", "ROI"),
        images={
            "mod_a": SpatialImage(array=src_arr, geometry=src_geom, intensity_unit="signal"),
            "ROI": SpatialImage(array=mask_arr, geometry=src_geom, intensity_unit="mask"),
        },
    )
    vc = VolumetricCohort.from_multimodal_cases([case]).preprocess(
        spacing_mm=1.0, image_interpolation="linear"
    )
    assert vc.cases is not None
    res_img = vc.cases[0].images["mod_a"]
    tgt_shape = res_img.geometry.shape

    sitk_src = sitk.GetImageFromArray(src_arr)
    sitk_src.SetSpacing((2.0, 2.0, 2.0))
    sitk_src.SetOrigin((0.0, 0.0, 0.0))
    sitk_ref = sitk.Image((tgt_shape[2], tgt_shape[1], tgt_shape[0]), sitk.sitkFloat32)
    sitk_ref.SetSpacing((1.0, 1.0, 1.0))
    sitk_ref.SetOrigin((0.0, 0.0, 0.0))
    sitk_lin = sitk.Resample(sitk_src, sitk_ref, sitk.Transform(), sitk.sitkLinear, 0.0)
    np.testing.assert_allclose(sitk.GetArrayFromImage(sitk_lin), res_img.array, atol=1e-4)


def test_additional_contract_and_edge_case_coverage() -> None:
    cases, meta = _make_cohort_cases(2)
    geom = _make_geom(shape=(6, 8, 8), spacing=(1.0, 1.0, 1.0), origin=(0.0, 0.0, 0.0))
    arr = np.linspace(0.0, 20.0, 6 * 8 * 8, dtype=np.float32).reshape((6, 8, 8))
    msk = np.zeros((6, 8, 8), dtype=np.bool_)
    msk[1:5, 2:6, 2:6] = True
    img = SpatialImage(array=arr, geometry=geom, intensity_unit="signal")
    mask_img = SpatialImage(array=msk, geometry=geom, intensity_unit="mask")

    # _resolve_identifiers & _parse_binary_labels edge cases.
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(cases, patient_ids=[None, "P2"])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(cases, patient_ids=[" ", "P2"])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(cases, labels=[[0], [1]])  # type: ignore[arg-type]
    bool_lbl = VolumetricCohort.from_multimodal_cases(cases, labels=np.array([True, False]))
    assert bool_lbl.labels is not None
    np.testing.assert_array_equal(bool_lbl.labels, np.array([1, 0], dtype=np.int64))
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(cases, labels=["a", "b"])  # type: ignore[list-item]
    with pytest.raises(InputError):
        VolumetricCohort.from_multimodal_cases(cases, labels=[0, 2])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(cases, patient_ids="P1")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_multimodal_cases(cases, site_ids="S1")  # type: ignore[arg-type]

    # _to_finite_float, _validate_shift_tuple, _validate_margin_mm, _validate_pair, names.
    vc = VolumetricCohort.from_multimodal_cases(
        cases,
        patient_ids=meta["patient_ids"],
        site_ids=meta["site_ids"],
    )
    with pytest.raises(InputError):
        vc.extract_radiomics(bin_width=float("nan"))
    with pytest.raises(InputError):
        vc.extract_radiomics(bin_width=True)  # type: ignore[arg-type]
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"s": {"mode": "shift", "shift_mm": "1,2,3"}})
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"s": {"mode": "shift", "shift_mm": (1.0, 2.0)}})
    with pytest.raises(InputError):
        vc.preprocess(margin_mm="bad")  # type: ignore[arg-type]
    with pytest.raises(InputError):
        vc.preprocess(margin_mm=(1.0, -0.5, 1.0))
    with pytest.raises(InputError):
        vc.preprocess(normalize="zscore", clip_percentiles="bad")  # type: ignore[arg-type]
    with pytest.raises(InputError):
        vc.preprocess(normalize="zscore", clip_percentiles=(10.0,))  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(rois=(" ",))

    # _parse_perturbations extra validation branches.
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(perturbations={" ": {"mode": "dilate"}})
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(perturbations={"p": "bad"})  # type: ignore[dict-item]
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"p": {}})
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations={"p": {"mode": "dilate", "radius_mm": -1.0}})
    with pytest.raises(ContractViolationError):
        vc.extract_radiomics(perturbations=[("dilate",)])  # type: ignore[list-item]
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations=[("warp", 1.0)])  # type: ignore[list-item]
    with pytest.raises(InputError):
        vc.extract_radiomics(perturbations=[("dilate", -1.0)])

    # Mask-only & scalar-only MultimodalCase paths.
    mask_only = MultimodalCase(
        case=CaseRef(case_id="MASK_ONLY"),
        expected_modalities=("ROI",),
        images={"ROI": mask_img},
    )
    vc_mask_only = VolumetricCohort.from_multimodal_cases([mask_only])
    vc_mask_res = vc_mask_only.preprocess(spacing_mm=2.0, crop_roi="ROI", margin_mm=0.0)
    assert vc_mask_res.cases is not None
    assert "ROI" in vc_mask_res.cases[0].images
    with pytest.raises(InputError, match="zero scalar"):
        vc_mask_only.preprocess(normalize="zscore")
    with pytest.raises(InputError, match="No scalar image"):
        vc_mask_only.extract_radiomics()

    scalar_only = MultimodalCase(
        case=CaseRef(case_id="SCALAR_ONLY"),
        expected_modalities=("mod_a",),
        images={"mod_a": img},
    )
    with pytest.raises(InputError, match="No ROI masks"):
        VolumetricCohort.from_multimodal_cases([scalar_only]).extract_radiomics()

    # RadiomicsStudyResult & VolumetricCohort __post_init__ guards.
    base_rad = vc.extract_radiomics(bin_width=10.0)
    with pytest.raises(ContractViolationError):
        RadiomicsStudyResult(
            cohort="bad",  # type: ignore[arg-type]
            perturbed_tables={},
            feature_groups={},
            feature_stability={},
            findings=(),
        )
    with pytest.raises(ContractViolationError):
        RadiomicsStudyResult(
            cohort=base_rad.cohort,
            perturbed_tables={" ": base_rad.cohort.table},
            feature_groups={},
            feature_stability={},
            findings=(),
        )
    with pytest.raises(ContractViolationError):
        RadiomicsStudyResult(
            cohort=base_rad.cohort,
            perturbed_tables={"p": "bad"},  # type: ignore[dict-item]
            feature_groups={},
            feature_stability={},
            findings=(),
        )
    with pytest.raises(ContractViolationError):
        VolumetricCohort(case_ids=("C1",), patient_ids=("P1",))
    with pytest.raises(ContractViolationError):
        VolumetricCohort(case_ids=(), patient_ids=(), _cases=())
    with pytest.raises(ContractViolationError):
        VolumetricCohort(
            case_ids=("C1", "C1"), patient_ids=("P1", "P2"), _cases=(cases[0], cases[0])
        )
    with pytest.raises(ContractViolationError):
        VolumetricCohort(case_ids=("C1",), patient_ids=("P1", "P2"), _cases=(cases[0],))
    with pytest.raises(ContractViolationError):
        VolumetricCohort(
            case_ids=("CASE_000",),
            patient_ids=("P1",),
            site_ids=("s1", "s2"),
            _cases=(cases[0],),
        )
    with pytest.raises(ContractViolationError):
        VolumetricCohort(
            case_ids=("CASE_000",),
            patient_ids=("P1",),
            labels=np.array([0, 1], dtype=np.int64),
            _cases=(cases[0],),
        )
    with pytest.raises(ContractViolationError):
        VolumetricCohort(
            case_ids=("CASE_000",),
            patient_ids=("P1",),
            event_times=np.array([1.0], dtype=np.float64),
            _cases=(cases[0],),
        )
    with pytest.raises(ContractViolationError):
        VolumetricCohort(
            case_ids=("CASE_000",),
            patient_ids=("P1",),
            time_unit=" ",
            _cases=(cases[0],),
        )
    with pytest.raises(ContractViolationError):
        VolumetricCohort(
            case_ids=("CASE_000",),
            patient_ids=("P1",),
            event_times=np.array([1.0, 2.0], dtype=np.float64),
            event_observed=np.array([True, False], dtype=np.bool_),
            _cases=(cases[0],),
        )
    with pytest.raises(ContractViolationError):
        VolumetricCohort(case_ids=("CASE_000",), patient_ids=("P1",), _cases=())
    with pytest.raises(ContractViolationError):
        VolumetricCohort(case_ids=("CASE_000",), patient_ids=("P1",), _cases=("bad",))  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        VolumetricCohort(case_ids=("OTHER_ID",), patient_ids=("P1",), _cases=(cases[0],))
    with pytest.raises(ContractViolationError):
        VolumetricCohort(case_ids=("C1",), patient_ids=("P1",), _loader_fn=lambda _k: cases[0])

    # from_aligned_volumes extra edge cases.
    vol = AlignedRTVolume(
        reference=img, modality="mod_x", masks={"ROI": mask_img}, dose=img, dvhs={}, findings=()
    )
    vol_dose_mod = AlignedRTVolume(
        reference=img, modality="dose", masks={}, dose=img, dvhs={}, findings=()
    )
    vol_blank_mod = AlignedRTVolume(
        reference=img, modality=" ", masks={}, dose=None, dvhs={}, findings=()
    )
    vol_blank_roi = AlignedRTVolume(
        reference=img, modality="mod_x", masks={" ": mask_img}, dose=None, dvhs={}, findings=()
    )
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes({"A": "bad"})  # type: ignore[dict-item]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes({"A": vol_dose_mod}, include_dose=True)
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes({"A": vol_blank_mod})
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes({"A": vol_blank_roi})
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes({" ": vol})
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([("A", vol)], include_dose="yes")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([("A", vol)], sanitize_ids="yes")  # type: ignore[arg-type]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([("A", vol), ("B",)])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([(" ", vol)])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([("A", "P", vol), ("B", vol)])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([(" ", "P", vol)])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([("A", " ", vol)])
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([("A", "P", "Q", vol)])  # type: ignore[list-item]
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([vol, vol], case_ids=("A",))
    # Empty mapping / non-iterable / duplicate key.
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_aligned_volumes([vol, vol], case_ids=("A", "A"))
    # Rebound case_id in from_multimodal_cases with sanitize_ids=True and survival arrays.
    res_surv = VolumetricCohort.from_multimodal_cases(
        cases,
        patient_ids=meta["patient_ids"],
        site_ids=meta["site_ids"],
        event_times=np.array([10.0, 20.0]),
        event_observed=np.array([True, False]),
        sanitize_ids=True,
    )
    assert res_surv.event_times is not None
    assert res_surv.event_observed is not None
    assert res_surv.event_times.flags.writeable is False
    assert res_surv.event_observed.flags.writeable is False
    # sanitize_ids=True with duplicate-after-sanitize raises.
    with pytest.raises(ContractViolationError):
        VolumetricCohort.from_case_loader(["A B", "A_B"], lambda _k: cases[0], sanitize_ids=True)
