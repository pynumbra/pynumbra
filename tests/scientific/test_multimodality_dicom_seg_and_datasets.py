# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from pynumbra import (
    CaseRef,
    SpatialGeometry,
    SpatialImage,
    align_rt_case,
    align_rt_volume,
    compute_dvh,
    decision_curve_analysis,
    discover_dicom_series,
    export_for_slicer,
    load_cbct_series,
    load_cbioportal_study_json,
    load_ct_series,
    load_dicom_seg,
    load_mr_series,
    load_openkbp_case_csv,
    load_pet_series,
    load_rtdose,
    plot_decision_curve,
    plot_dvh_curves,
    plot_orthogonal_slices,
)
from pynumbra.errors import (
    ContractViolationError,
    GeometryError,
    InputError,
    MissingMetadataError,
    SeriesSelectionError,
    UnsupportedInputError,
)
from pynumbra.imaging.rt import RTDOSE_SOP_CLASS_UID
from pynumbra.imaging.synthetic import SyntheticCTSpec, write_synthetic_ct_series


def _write_volume_dicom_stack(
    directory: Path,
    *,
    modality: str,
    sop_class_uid: str,
    shape: tuple[int, int, int] = (4, 8, 8),
    spacing_rc: tuple[float, float] = (1.5, 1.5),
    slice_spacing: float = 2.0,
    for_uid: str | None = None,
    units: str | None = None,
    with_rescale: bool = False,
) -> tuple[str, np.ndarray]:
    directory.mkdir(parents=True, exist_ok=True)
    for_uid_val = for_uid or generate_uid()
    series_uid = generate_uid()
    study_uid = generate_uid()
    arr = np.arange(int(np.prod(shape)), dtype=np.uint16).reshape(shape)

    for k in range(shape[0]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = sop_class_uid  # type: ignore[assignment]
        sop_inst = generate_uid()
        meta.MediaStorageSOPInstanceUID = sop_inst  # type: ignore[assignment]
        meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(str(directory / f"{k:04d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128)
        ds.Modality = modality
        ds.SOPClassUID = sop_class_uid
        ds.SOPInstanceUID = sop_inst
        ds.SeriesInstanceUID = series_uid
        ds.StudyInstanceUID = study_uid
        ds.FrameOfReferenceUID = for_uid_val
        ds.Rows = shape[1]
        ds.Columns = shape[2]
        ds.PixelSpacing = [spacing_rc[0], spacing_rc[1]]
        ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
        ds.ImagePositionPatient = [-6.0, -6.0, float(k) * slice_spacing]
        ds.SliceThickness = slice_spacing
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        if with_rescale:
            ds.RescaleSlope = 2.0
            ds.RescaleIntercept = 1.0
        if units is not None:
            ds.Units = units
        ds.PixelData = arr[k].tobytes()
        ds.save_as(directory / f"{k:04d}.dcm", enforce_file_format=True)
    return for_uid_val, arr


def _write_binary_seg_dicom(
    path: Path,
    *,
    for_uid: str,
    shape: tuple[int, int, int],
    seg_type: str = "BINARY",
) -> Path:
    meta = FileMetaDataset()
    sop_inst = generate_uid()
    meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.66.4"  # type: ignore[assignment]
    meta.MediaStorageSOPInstanceUID = sop_inst  # type: ignore[assignment]
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "SEG"
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.66.4"
    ds.SOPInstanceUID = sop_inst
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = for_uid
    ds.SegmentationType = seg_type
    ds.Rows = shape[1]
    ds.Columns = shape[2]
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 8 if seg_type != "BINARY" else 1
    ds.BitsStored = ds.BitsAllocated
    ds.HighBit = ds.BitsAllocated - 1
    ds.PixelRepresentation = 0

    seg_item = Dataset()
    seg_item.SegmentNumber = 1
    seg_item.SegmentLabel = "Target"
    seg_item.SegmentAlgorithmType = "MANUAL"
    ds.SegmentSequence = Sequence([seg_item])

    shared = Dataset()
    pm = Dataset()
    pm.PixelSpacing = [1.5, 1.5]
    shared.PixelMeasuresSequence = Sequence([pm])
    po = Dataset()
    po.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    shared.PlaneOrientationSequence = Sequence([po])
    ds.SharedFunctionalGroupsSequence = Sequence([shared])

    pffg = []
    frames = np.zeros((2, shape[1], shape[2]), dtype=np.uint8)
    frames[0, 2:5, 2:5] = 1
    frames[1, 2:5, 2:5] = 1
    for _frame_k, slice_idx in enumerate((1, 2)):
        fg = Dataset()
        pp = Dataset()
        pp.ImagePositionPatient = [-6.0, -6.0, float(slice_idx) * 2.0]
        fg.PlanePositionSequence = Sequence([pp])
        si = Dataset()
        si.ReferencedSegmentNumber = 1
        fg.SegmentIdentificationSequence = Sequence([si])
        pffg.append(fg)
    ds.PerFrameFunctionalGroupsSequence = Sequence(pffg)
    ds.NumberOfFrames = 2
    if seg_type == "BINARY":
        packed = np.packbits(frames.ravel(), bitorder="little")
        ds.PixelData = packed.tobytes()
    else:
        ds.PixelData = frames.tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def _write_rtdose_dicom(path: Path, *, for_uid: str, shape: tuple[int, int, int]) -> Path:
    meta = FileMetaDataset()
    sop_inst = generate_uid()
    meta.MediaStorageSOPClassUID = RTDOSE_SOP_CLASS_UID  # type: ignore[assignment]
    meta.MediaStorageSOPInstanceUID = sop_inst  # type: ignore[assignment]
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
    ds.Modality = "RTDOSE"
    ds.SOPClassUID = RTDOSE_SOP_CLASS_UID
    ds.SOPInstanceUID = sop_inst
    ds.SeriesInstanceUID = generate_uid()
    ds.StudyInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = for_uid
    ds.Rows = shape[1]
    ds.Columns = shape[2]
    ds.NumberOfFrames = shape[0]
    ds.PixelSpacing = [1.5, 1.5]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.ImagePositionPatient = [-6.0, -6.0, 0.0]
    ds.GridFrameOffsetVector = [float(k) * 2.0 for k in range(shape[0])]
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.DoseGridScaling = 0.01
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = np.full(shape, 5000, dtype=np.uint16).tobytes()
    ds.save_as(path, enforce_file_format=True)
    return path


def test_load_mr_pet_cbct_seg_and_align_rt_volume(tmp_path: Path) -> None:
    mr_dir = tmp_path / "mr"
    for_uid, raw_mr = _write_volume_dicom_stack(
        mr_dir, modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4"
    )
    disc = discover_dicom_series(mr_dir)
    assert len(disc.mr_image_series()) == 1

    mr = load_mr_series(mr_dir)
    assert mr.modality == "MR"
    assert mr.image.intensity_unit == "MR_signal"
    assert np.allclose(mr.image.array, raw_mr.astype(np.float32))
    assert mr.summary()["modality"] == "MR"

    seg_path = _write_binary_seg_dicom(tmp_path / "seg.dcm", for_uid=for_uid, shape=(4, 8, 8))
    seg = load_dicom_seg(seg_path, reference_geometry=mr.image.geometry)
    assert seg.segment_labels == ("Target",)
    assert int(np.count_nonzero(seg.masks["Target"].array)) == 18

    seg_standalone = load_dicom_seg(seg_path)
    assert seg_standalone.masks["Target"].geometry.shape == (2, 8, 8)
    assert seg_standalone.summary()["n_segments"] == 1

    dose_path = _write_rtdose_dicom(tmp_path / "rtdose.dcm", for_uid=for_uid, shape=(4, 8, 8))
    rtdose = load_rtdose(dose_path)

    aligned = align_rt_volume(mr, rtdose=rtdose, dicom_seg=seg)
    assert "Target" in aligned.dvhs
    assert aligned.dvhs["Target"].mean_gy == pytest.approx(50.0)

    # PET series with explicit BQML Units
    pet_dir = tmp_path / "pet"
    _write_volume_dicom_stack(
        pet_dir,
        modality="PT",
        sop_class_uid="1.2.840.10008.5.1.4.1.1.128",
        units="BQML",
        with_rescale=True,
    )
    pet = load_pet_series(pet_dir)
    assert pet.image.intensity_unit == "PET_BQML"
    assert float(pet.image.array[0, 0, 0]) == pytest.approx(1.0)

    # CBCT series caveat
    ct_dir = tmp_path / "cbct"
    write_synthetic_ct_series(ct_dir, SyntheticCTSpec(shape=(4, 16, 16)))
    cbct = load_cbct_series(ct_dir)
    assert any(f.code == "cbct_hu_calibration_caveat" for f in cbct.findings)

    # Rejections
    bad_seg = _write_binary_seg_dicom(
        tmp_path / "seg_frac.dcm", for_uid=for_uid, shape=(4, 8, 8), seg_type="FRACTIONAL"
    )
    with pytest.raises(UnsupportedInputError, match="BINARY"):
        load_dicom_seg(bad_seg)
    with pytest.raises(SeriesSelectionError, match="No conventional CT"):
        load_ct_series(mr_dir)
    with pytest.raises(MissingMetadataError, match="RescaleSlope"):
        load_ct_series(mr_dir, series=disc.mr_image_series()[0].series_key)

    # Exercise align_rt_case with dicom_seg (mismatch & matching FOR), coarser dose, SpatialImage
    with pytest.raises(GeometryError, match="FrameOfReferenceUID"):
        align_rt_case(cbct, dicom_seg=seg_standalone)
    cbct_for = cbct.image.geometry.frame_of_reference_uid
    assert cbct_for is not None
    cbct_seg_path = _write_binary_seg_dicom(
        tmp_path / "seg_cbct.dcm", for_uid=cbct_for, shape=(4, 16, 16)
    )
    cbct_seg = load_dicom_seg(cbct_seg_path)
    ct_aligned = align_rt_case(cbct, dicom_seg=cbct_seg)
    assert "Target" in ct_aligned.masks

    coarse_dose_path = _write_rtdose_dicom(
        tmp_path / "rtdose_coarse.dcm", for_uid=for_uid, shape=(2, 4, 4)
    )
    coarse_dose = load_rtdose(coarse_dose_path)
    aligned_raw = align_rt_volume(
        mr.image,
        modality="MR_CUSTOM",
        rtdose=coarse_dose,
        dicom_seg=seg,
    )
    assert aligned_raw.dose_was_resampled is True
    assert aligned_raw.build_manifest(case=None).to_dict()["inputs"]["modality"] == "MR_CUSTOM"
    assert aligned_raw.build_manifest(case=CaseRef("MR_01")).to_dict()["case"]["case_id"] == "MR_01"

    # Multi-series MR selection, missing PET Units warning, and Enhanced MR rejection
    mr_multi = tmp_path / "mr_multi"
    _write_volume_dicom_stack(
        mr_multi / "s1", modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4"
    )
    _write_volume_dicom_stack(
        mr_multi / "s2", modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4"
    )
    disc_m = discover_dicom_series(mr_multi, recursive=True)
    with pytest.raises(SeriesSelectionError, match="Multiple MR"):
        load_mr_series(mr_multi, recursive=True)
    mr_sel = load_mr_series(mr_multi, series=disc_m.mr_image_series()[0].series_key, recursive=True)
    assert mr_sel.modality == "MR"

    pet_nounits = tmp_path / "pet_nounits"
    _write_volume_dicom_stack(
        pet_nounits, modality="PT", sop_class_uid="1.2.840.10008.5.1.4.1.1.128", units=None
    )
    pet_warn = load_pet_series(pet_nounits)
    assert pet_warn.image.intensity_unit == "PET_signal"
    assert any(f.code == "pet_units_missing_or_mixed" for f in pet_warn.findings)
    assert len(discover_dicom_series(pet_nounits).pt_image_series()) == 1
    assert len(discover_dicom_series(seg_path.parent).seg_series()) >= 1

    # Duplicate SEG label disambiguation + empty segment + mismatched FrameOfReferenceUID
    import pydicom as _pd

    ds_dup = _pd.dcmread(seg_path)
    seg2 = Dataset()
    seg2.SegmentNumber = 2
    seg2.SegmentLabel = "Target"
    ds_dup.SegmentSequence.append(seg2)
    dup_seg_path = tmp_path / "seg_dup.dcm"
    ds_dup.save_as(dup_seg_path, enforce_file_format=True)
    seg_dup = load_dicom_seg(dup_seg_path, reference_geometry=mr.image.geometry)
    assert seg_dup.segment_labels == ("Target", "Target_2")
    assert any(f.code == "dicom_seg_duplicate_labels_disambiguated" for f in seg_dup.findings)

    bad_for_geom = SpatialGeometry(
        shape=(4, 8, 8), affine=mr.image.geometry.affine, frame_of_reference_uid="1.2.3.4"
    )
    with pytest.raises(GeometryError, match="FrameOfReferenceUID"):
        load_dicom_seg(seg_path, reference_geometry=bad_for_geom)
    ds_noseg = _pd.dcmread(seg_path)
    del ds_noseg.SegmentSequence
    no_seg_p = tmp_path / "seg_noseg.dcm"
    ds_noseg.save_as(no_seg_p, enforce_file_format=True)
    with pytest.raises(MissingMetadataError, match="SegmentSequence"):
        load_dicom_seg(no_seg_p)

    # Extra dicom_series validation rejections (inconsistent dims, Enhanced MR, wrong modality)
    bad_mr_dir = tmp_path / "bad_mr_dim"
    _write_volume_dicom_stack(bad_mr_dir, modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4")
    ds_slice1 = _pd.dcmread(bad_mr_dir / "0001.dcm")
    ds_slice1.Rows = 16
    ds_slice1.save_as(bad_mr_dir / "0001.dcm", enforce_file_format=True)
    with pytest.raises(GeometryError, match="Inconsistent image dimensions"):
        load_mr_series(bad_mr_dir)

    enh_mr_dir = tmp_path / "enh_mr"
    _write_volume_dicom_stack(
        enh_mr_dir, modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4.1"
    )
    with pytest.raises(UnsupportedInputError, match="Enhanced MR"):
        load_mr_series(enh_mr_dir)
    with pytest.raises(SeriesSelectionError, match="No MR Image Storage"):
        load_mr_series(pet_nounits)
    with pytest.raises(UnsupportedInputError, match="Selected series has Modality='PT'"):
        load_mr_series(pet_nounits, series=discover_dicom_series(pet_nounits).series[0].series_key)

    # Exercise align_rt_volume(CTSeries), inconsistent PixelSpacing, and IOP rejections
    aligned_ct_vol = align_rt_volume(cbct, dicom_seg=cbct_seg)
    assert aligned_ct_vol.modality == "CT"
    bad_ps_dir = tmp_path / "bad_mr_ps"
    _write_volume_dicom_stack(bad_ps_dir, modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4")
    ds_ps = _pd.dcmread(bad_ps_dir / "0001.dcm")
    ds_ps.PixelSpacing = [3.0, 3.0]
    ds_ps.save_as(bad_ps_dir / "0001.dcm", enforce_file_format=True)
    with pytest.raises(GeometryError, match="PixelSpacing"):
        load_mr_series(bad_ps_dir)

    bad_iop_dir = tmp_path / "bad_mr_iop"
    _write_volume_dicom_stack(bad_iop_dir, modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4")
    ds_iop = _pd.dcmread(bad_iop_dir / "0001.dcm")
    ds_iop.ImageOrientationPatient = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]
    ds_iop.save_as(bad_iop_dir / "0001.dcm", enforce_file_format=True)
    with pytest.raises(GeometryError, match="ImageOrientationPatient"):
        load_mr_series(bad_iop_dir)

    # MR acquisition metadata extraction & FOR mismatch rejection
    mr_meta_dir = tmp_path / "mr_meta"
    _write_volume_dicom_stack(mr_meta_dir, modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4")
    for p_dcm in sorted(mr_meta_dir.glob("*.dcm")):
        d_m = _pd.dcmread(p_dcm)
        d_m.EchoTime = 95.0
        d_m.RepetitionTime = 700.0
        d_m.MagneticFieldStrength = 1.5
        d_m.ScanningSequence = "SE"
        d_m.save_as(p_dcm, enforce_file_format=True)
    mr_meta = load_mr_series(mr_meta_dir)
    assert mr_meta.acquisition_metadata["echo_time_ms"] == pytest.approx(95.0)
    assert mr_meta.acquisition_metadata["scanning_sequence"] == "SE"

    d_for = _pd.dcmread(mr_meta_dir / "0001.dcm")
    d_for.FrameOfReferenceUID = generate_uid()
    d_for.save_as(mr_meta_dir / "0001.dcm", enforce_file_format=True)
    with pytest.raises(GeometryError, match="FrameOfReferenceUID"):
        load_mr_series(mr_meta_dir)

    # SEG missing PixelSpacing / wrong modality
    ds_bad_seg = _pd.dcmread(seg_path)
    ds_bad_seg.Modality = "CT"
    bad_mod_seg = tmp_path / "bad_mod_seg.dcm"
    ds_bad_seg.save_as(bad_mod_seg, enforce_file_format=True)
    with pytest.raises(UnsupportedInputError, match="Expected Modality 'SEG'"):
        load_dicom_seg(bad_mod_seg)


def test_cbioportal_and_openkbp_dataset_loaders(tmp_path: Path) -> None:
    cb_json = tmp_path / "study.json"
    cb_payload = {
        "study_id": "test_hnsc",
        "patient_ids": ["RAW_PAT_ALPHA", "RAW_PAT_BETA", "RAW_PAT_SKIP"],
        "clinical": [
            {"patientId": "RAW_PAT_ALPHA", "clinicalAttributeId": "AGE", "value": "62"},
            {"patientId": "RAW_PAT_ALPHA", "clinicalAttributeId": "SEX", "value": "Male"},
            {
                "patientId": "RAW_PAT_ALPHA",
                "clinicalAttributeId": "CLINICAL_STAGE",
                "value": "Stage IVA",
            },
            {
                "patientId": "RAW_PAT_ALPHA",
                "clinicalAttributeId": "HPV_STATUS_P16",
                "value": "Positive",
            },
            {"patientId": "RAW_PAT_ALPHA", "clinicalAttributeId": "OS_MONTHS", "value": "30.5"},
            {"patientId": "RAW_PAT_ALPHA", "clinicalAttributeId": "OS_STATUS", "value": "0:LIVING"},
            {"patientId": "RAW_PAT_BETA", "clinicalAttributeId": "AGE", "value": "55"},
            {"patientId": "RAW_PAT_BETA", "clinicalAttributeId": "SEX", "value": "Female"},
            {"patientId": "RAW_PAT_BETA", "clinicalAttributeId": "OS_MONTHS", "value": "12.0"},
            {
                "patientId": "RAW_PAT_BETA",
                "clinicalAttributeId": "OS_STATUS",
                "value": "1:DECEASED",
            },
            {"patientId": "RAW_PAT_SKIP", "clinicalAttributeId": "OS_MONTHS", "value": "NA"},
        ],
        "mutations": [
            {"patientId": "RAW_PAT_BETA", "gene": {"hugoGeneSymbol": "TP53"}},
        ],
        "mrna_zscores": [
            {"patientId": "RAW_PAT_ALPHA", "entrezGeneId": 1956, "value": 1.25},
        ],
    }
    cb_json.write_text(json.dumps(cb_payload), encoding="utf-8")
    cohort = load_cbioportal_study_json(cb_json)
    assert cohort.clinical.n_samples == 2
    assert "RAW_PAT_ALPHA" not in cohort.patient_ids
    assert cohort.mutations.values[1, 0] == 1.0
    assert np.isnan(cohort.transcriptomics.values[1, 0])

    # OpenKBP sparse CSV fixture
    kbp_dir = tmp_path / "openkbp_pt01"
    kbp_dir.mkdir()
    shape = (4, 4, 4)
    (kbp_dir / "ct.csv").write_text("0,20.0\n1,40.0\n", encoding="utf-8")
    (kbp_dir / "dose.csv").write_text("0,60.0\n1,58.0\n", encoding="utf-8")
    (kbp_dir / "possible_dose_mask.csv").write_text("0,\n1,\n", encoding="utf-8")
    (kbp_dir / "PTV70.csv").write_text("0,\n1,\n", encoding="utf-8")
    kbp = load_openkbp_case_csv(kbp_dir, shape=shape, rois=["PTV70"])
    assert float(kbp.ct.array[0, 0, 0]) == pytest.approx(20.0)
    assert float(kbp.dose.array[0, 0, 1]) == pytest.approx(58.0)  # type: ignore[union-attr]
    assert kbp.possible_dose_mask is not None
    assert int(np.count_nonzero(kbp.masks["PTV70"].array)) == 2

    with pytest.raises(InputError, match="does not exist"):
        load_cbioportal_study_json(tmp_path / "missing.json")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not_json", encoding="utf-8")
    with pytest.raises(InputError, match="parse JSON"):
        load_cbioportal_study_json(bad_json)
    with pytest.raises(InputError, match="does not exist"):
        load_openkbp_case_csv(tmp_path / "no_dir")
    with pytest.raises(InputError, match="Requested OpenKBP ROI"):
        load_openkbp_case_csv(kbp_dir, shape=shape, rois=["MISSING_ROI"])


def test_viz_optional_extra_and_plotting_contracts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    geom = SpatialGeometry(shape=(4, 6, 6), affine=np.diag([2.0, 1.0, 1.0, 1.0]))
    img = SpatialImage(
        array=np.ones((4, 6, 6), dtype=np.float32), geometry=geom, intensity_unit="HU"
    )
    mask = SpatialImage(array=np.ones((4, 6, 6), dtype=bool), geometry=geom, intensity_unit="mask")
    dose = SpatialImage(
        array=np.full((4, 6, 6), 50.0, dtype=np.float32), geometry=geom, intensity_unit="Gy"
    )
    dvh = compute_dvh(dose, mask, roi_name="PTV")
    dca = decision_curve_analysis([1, 0, 1, 0], [0.8, 0.2, 0.7, 0.3], thresholds=[0.3, 0.5])

    # Simulate missing matplotlib
    real_import = builtins.__import__

    def _no_mpl(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("matplotlib"):
            raise ImportError("No module named 'matplotlib'")
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "matplotlib", raising=False)
    monkeypatch.delitem(sys.modules, "matplotlib.pyplot", raising=False)
    monkeypatch.setattr(builtins, "__import__", _no_mpl)
    with pytest.raises(UnsupportedInputError, match="viz"):
        plot_orthogonal_slices(img)

    monkeypatch.setattr(builtins, "__import__", real_import)

    # Simulate matplotlib.pyplot cleanly to exercise plotting logic
    class _FakeAx:
        def imshow(self, *args: Any, **kwargs: Any) -> None:
            return None

        def contour(self, *args: Any, **kwargs: Any) -> None:
            return None

        def plot(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_title(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_xlabel(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_ylabel(self, *args: Any, **kwargs: Any) -> None:
            return None

        def set_ylim(self, *args: Any, **kwargs: Any) -> None:
            return None

        def grid(self, *args: Any, **kwargs: Any) -> None:
            return None

        def legend(self, *args: Any, **kwargs: Any) -> None:
            return None

        def axis(self, *args: Any, **kwargs: Any) -> None:
            return None

    class _FakeFig:
        def suptitle(self, *args: Any, **kwargs: Any) -> None:
            return None

        def tight_layout(self) -> None:
            return None

        def savefig(self, path: Any, **kwargs: Any) -> None:
            Path(path).write_bytes(b"png")

    fake_plt = SimpleNamespace(
        subplots=lambda *args, **kwargs: (
            _FakeFig(),
            [_FakeAx(), _FakeAx(), _FakeAx()] if len(args) >= 2 and args[1] == 3 else _FakeAx(),
        )
    )
    monkeypatch.setitem(sys.modules, "matplotlib", SimpleNamespace(pyplot=fake_plt))
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", fake_plt)

    fig1 = plot_orthogonal_slices(
        img,
        center_kji=(1, 2, 2),
        mask=mask,
        dose=dose,
        overlay=img,
        title="Demo",
        save_path=tmp_path / "ortho.png",
    )
    assert fig1 is not None
    assert (tmp_path / "ortho.png").is_file()
    plot_dvh_curves({"PTV": dvh}, save_path=tmp_path / "dvh.png")
    plot_decision_curve(dca, save_path=tmp_path / "dca.png")
    assert (tmp_path / "dvh.png").is_file()
    assert (tmp_path / "dca.png").is_file()

    with pytest.raises(ContractViolationError, match="boolean"):
        plot_orthogonal_slices(img, mask=img)
    with pytest.raises(ContractViolationError, match="at least one DVHResult"):
        plot_dvh_curves({})
    with pytest.raises(ContractViolationError, match="DecisionCurveResult"):
        plot_decision_curve("bad")  # type: ignore[arg-type]
    bad_geom = SpatialGeometry(shape=(2, 2, 2), affine=np.eye(4))
    with pytest.raises(GeometryError, match="shape"):
        plot_orthogonal_slices(
            img,
            dose=SpatialImage(
                array=np.zeros((2, 2, 2), dtype=np.float32), geometry=bad_geom, intensity_unit="Gy"
            ),
        )


def test_align_rt_volume_slicer_export(tmp_path: Path) -> None:
    pytest.importorskip("nibabel")
    mr_dir = tmp_path / "mr"
    for_uid, _ = _write_volume_dicom_stack(
        mr_dir, modality="MR", sop_class_uid="1.2.840.10008.5.1.4.1.1.4"
    )
    mr = load_mr_series(mr_dir)
    seg_path = _write_binary_seg_dicom(tmp_path / "seg.dcm", for_uid=for_uid, shape=(4, 8, 8))
    seg = load_dicom_seg(seg_path, reference_geometry=mr.image.geometry)
    dose_path = _write_rtdose_dicom(tmp_path / "rtdose.dcm", for_uid=for_uid, shape=(4, 8, 8))
    rtdose = load_rtdose(dose_path)

    aligned = align_rt_volume(mr, rtdose=rtdose, dicom_seg=seg)
    out_dir = tmp_path / "slicer_mr"
    written = export_for_slicer(aligned, out_dir)
    assert (out_dir / "mr.nii.gz").is_file()
    assert "mr" in written


def test_load_cohort_csv_missingness_pseudonymization_and_lineage(tmp_path: Path) -> None:
    from pynumbra.imaging.datasets import TabularCohort, load_cohort_csv

    csv_path = tmp_path / "my_clinical_cohort.csv"
    csv_path.write_text(
        "\n".join(
            [
                "patient_id,age,pack_years,biomarker,os_months,os_event,label,score,site",
                "MRN-ALPHA-001,62.5,,1.25,18.0,1,1,0.82,site_a",
                "MRN-ALPHA-001,62.5,NA,1.50,24.5,0,0,0.28,site_a",
                "MRN-BETA-999,55.0,30.0,[Not Available],12.0,1,1,0.71,",
                "MRN-GAMMA-777,70.0,15.5,null,36.0,0,0,0.19,site_b",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    cohort = load_cohort_csv(
        csv_path,
        time_col="os_months",
        event_col="os_event",
        label_col="label",
        score_col="score",
        subgroup_col="site",
        patient_col="patient_id",
        time_unit="days",
    )
    assert isinstance(cohort, TabularCohort)
    assert cohort.cohort_name == "my_clinical_cohort"
    assert cohort.sample_ids == ("CASE_0000", "CASE_0001", "CASE_0002", "CASE_0003")
    # Distinct raw patient IDs mapped consistently to sequential PAT_0000..PAT_0002
    assert cohort.patient_ids == ("PAT_0000", "PAT_0000", "PAT_0001", "PAT_0002")
    assert cohort.features.feature_names == ("age", "pack_years", "biomarker")
    assert cohort.time_unit == "days"

    # Explicit NaN missingness preserved (never coerced to 0.0)
    assert np.isnan(cohort.features.values[0, 1])
    assert np.isnan(cohort.features.values[1, 1])
    assert np.isnan(cohort.features.values[2, 2])
    assert np.isnan(cohort.features.values[3, 2])
    miss = cohort.features.missing_fraction_by_feature()
    assert miss["age"] == pytest.approx(0.0)
    assert miss["pack_years"] == pytest.approx(0.5)
    assert miss["biomarker"] == pytest.approx(0.5)

    assert cohort.event_times is not None
    assert cohort.event_observed is not None
    assert cohort.labels is not None
    assert cohort.scores is not None
    assert np.allclose(cohort.event_times, [18.0, 24.5, 12.0, 36.0])
    assert cohort.event_observed.tolist() == [1, 0, 1, 0]
    assert cohort.labels.tolist() == [1, 0, 1, 0]
    assert np.allclose(cohort.scores, [0.82, 0.28, 0.71, 0.19])
    assert cohort.subgroups == ("site_a", "site_a", None, "site_b")

    # Frozen arrays & zero raw identifier/path leakage
    with pytest.raises(ValueError, match="read-only"):
        cohort.event_times[0] = 999.0
    assert len(cohort.lineage) == 1
    assert cohort.lineage[0].name == "datasets.load_cohort_csv"
    assert cohort.features.lineage == cohort.lineage
    serialized = repr(cohort.lineage[0].to_dict()) + repr(cohort.case_records)
    for forbidden in ("MRN-ALPHA", "MRN-BETA", "MRN-GAMMA", str(tmp_path)):
        assert forbidden not in serialized


def test_load_cohort_csv_rejects_malformed_and_invalid_inputs(tmp_path: Path) -> None:
    from pynumbra.errors import InputError
    from pynumbra.imaging.datasets import load_cohort_csv

    with pytest.raises(InputError, match="does not exist"):
        load_cohort_csv(tmp_path / "missing.csv")

    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(InputError, match="empty"):
        load_cohort_csv(empty_csv)

    dup_hdr = tmp_path / "dup.csv"
    dup_hdr.write_text("a,a\n1,2\n", encoding="utf-8")
    with pytest.raises(InputError, match="duplicate"):
        load_cohort_csv(dup_hdr)

    blank_hdr = tmp_path / "blank_hdr.csv"
    blank_hdr.write_text("a,\n1,2\n", encoding="utf-8")
    with pytest.raises(InputError, match="empty column"):
        load_cohort_csv(blank_hdr)

    ragged = tmp_path / "ragged.csv"
    ragged.write_text("a,b\n1,2\n3\n", encoding="utf-8")
    with pytest.raises(InputError, match="Malformed CSV row"):
        load_cohort_csv(ragged)

    hdr_only = tmp_path / "hdr_only.csv"
    hdr_only.write_text("a,b\n", encoding="utf-8")
    with pytest.raises(InputError, match="zero data rows"):
        load_cohort_csv(hdr_only)

    no_feats = tmp_path / "no_feats.csv"
    no_feats.write_text("os_time,os_event\n10,1\n", encoding="utf-8")
    with pytest.raises(InputError, match="zero feature columns"):
        load_cohort_csv(no_feats, time_col="os_time", event_col="os_event")

    non_num = tmp_path / "non_num.csv"
    non_num.write_text("a,b\n1,foo\n", encoding="utf-8")
    with pytest.raises(InputError, match="Non-numeric"):
        load_cohort_csv(non_num)

    all_nan = tmp_path / "all_nan.csv"
    all_nan.write_text("a,b\n,NA\nnull,\n", encoding="utf-8")
    with pytest.raises(InputError, match="zero finite numeric"):
        load_cohort_csv(all_nan)

    unpaired = tmp_path / "unpaired.csv"
    unpaired.write_text("a,t\n1,10\n", encoding="utf-8")
    with pytest.raises(InputError, match="both be provided"):
        load_cohort_csv(unpaired, time_col="t")

    bad_ev = tmp_path / "bad_ev.csv"
    bad_ev.write_text("a,t,e\n1,10,2\n", encoding="utf-8")
    with pytest.raises(InputError, match="0 or 1"):
        load_cohort_csv(bad_ev, time_col="t", event_col="e")

    bad_lbl = tmp_path / "bad_lbl.csv"
    bad_lbl.write_text("a,y\n1,yes\n", encoding="utf-8")
    with pytest.raises(InputError, match="0 or 1"):
        load_cohort_csv(bad_lbl, label_col="y")

    neg_t = tmp_path / "neg_t.csv"
    neg_t.write_text("a,t,e\n1,-5,1\n", encoding="utf-8")
    with pytest.raises(InputError, match="Negative value"):
        load_cohort_csv(neg_t, time_col="t", event_col="e")

    bad_score = tmp_path / "bad_score.csv"
    bad_score.write_text("a,s\n1,inf\n", encoding="utf-8")
    with pytest.raises(InputError, match="Non-finite"):
        load_cohort_csv(bad_score, score_col="s")

    # CA-001: Duplicate role column mappings must fail loudly without leaking raw IDs
    dup_roles = tmp_path / "dup_roles.csv"
    dup_roles.write_text(
        "pid,a,os_t,os_e\nRAW_MRN_0001,1.0,5.0,1\nRAW_MRN_0002,2.0,8.0,0\n",
        encoding="utf-8",
    )
    with pytest.raises(InputError, match="cannot be assigned to both") as exc_pid:
        load_cohort_csv(
            dup_roles,
            time_col="os_t",
            event_col="os_e",
            patient_col="pid",
            subgroup_col="pid",
        )
    assert "RAW_MRN_" not in str(exc_pid.value)

    dup_ep = tmp_path / "dup_ep.csv"
    dup_ep.write_text("a,x\n1.0,0\n2.0,1\n", encoding="utf-8")
    with pytest.raises(InputError, match="cannot be assigned to both"):
        load_cohort_csv(dup_ep, time_col="x", event_col="x")


def test_tabular_cohort_post_init_validation() -> None:
    """CA-002: TabularCohort.__post_init__ enforces alignment, shape, and domain invariants."""
    from pynumbra.core.splits import CaseRecord
    from pynumbra.core.tabular import FeatureTable
    from pynumbra.imaging.datasets import TabularCohort

    feats = FeatureTable(
        values=np.array([[1.0], [2.0]], dtype=np.float64),
        feature_names=("f1",),
        sample_ids=("CASE_0000", "CASE_0001"),
        patient_ids=("PAT_0000", "PAT_0001"),
        modality="clinical",
    )

    with pytest.raises(ContractViolationError, match="sample_ids"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_9999",),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
        )
    with pytest.raises(ContractViolationError, match="patient_ids"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_9999", "PAT_0001"),
            features=feats,
        )
    with pytest.raises(ContractViolationError, match="time_unit"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
            event_times=np.array([1.0, 2.0]),
            event_observed=np.array([0, 1]),
            time_unit="  ",
        )
    with pytest.raises(ContractViolationError, match="event_times must be 1D"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
            event_times=np.array([1.0]),
            event_observed=np.array([1]),
            time_unit="months",
        )
    with pytest.raises(ContractViolationError, match="non-negative"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
            event_times=np.array([-5.0, 2.0]),
            event_observed=np.array([0, 1]),
            time_unit="months",
        )
    with pytest.raises(ContractViolationError, match="finite"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
            scores=np.array([0.5, np.inf]),
        )
    with pytest.raises(ContractViolationError, match="float dtype"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
            event_times=np.array([1.0, 2.0]),
            event_observed=np.array([0.7, 2.7]),  # type: ignore[arg-type]
            time_unit="months",
        )
    with pytest.raises(ContractViolationError, match="binary"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
            labels=np.array([0, 9]),
        )
    with pytest.raises(ContractViolationError, match="subgroups"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
            subgroups=("a",),
        )
    with pytest.raises(ContractViolationError, match="case_records"):
        TabularCohort(
            cohort_name="c",
            sample_ids=("CASE_0000", "CASE_0001"),
            patient_ids=("PAT_0000", "PAT_0001"),
            features=feats,
            case_records=(CaseRecord(case_id="CASE_0000", patient_id="PAT_0000"),),
        )
