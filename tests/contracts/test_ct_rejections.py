# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import shutil

import numpy as np
import pytest
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence
from pydicom.uid import UID, JPEGBaseline8Bit, generate_uid
from pydicom.valuerep import DSfloat

from fixtures.dicom import (
    copy_pydicom_ct_small,
    index_encoded_stored_values,
    write_mutated_ct_series,
)
from pynumbra.core import GeometryTolerance
from pynumbra.errors import (
    GeometryError,
    InputError,
    MissingMetadataError,
    SeriesSelectionError,
    UnsupportedInputError,
)
from pynumbra.imaging import SyntheticCTSpec, build_synthetic_ct_datasets, load_ct_series
from pynumbra.imaging.ct import _validate_ct_headers


def test_reject_duplicate_slice_positions(tmp_path) -> None:
    def mut(datasets: list[Dataset]) -> None:
        datasets[2].ImagePositionPatient = list(datasets[1].ImagePositionPatient)

    write_mutated_ct_series(tmp_path, mutator=mut)
    with pytest.raises(GeometryError, match="Duplicate"):
        load_ct_series(tmp_path)


def test_reject_missing_middle_slice_irregular_spacing(tmp_path) -> None:
    def mut(datasets: list[Dataset]) -> None:
        # Move slice 2 by +1.0 mm (exceeds default 0.01 mm tolerance)
        ipp = [float(v) for v in datasets[2].ImagePositionPatient]
        ipp[2] += 1.0
        datasets[2].ImagePositionPatient = [DSfloat(v, auto_format=True) for v in ipp]

    write_mutated_ct_series(tmp_path, mutator=mut)
    with pytest.raises(GeometryError, match="Irregular slice spacing"):
        load_ct_series(tmp_path)


def test_reject_gantry_tilt_shear_non_collinear(tmp_path) -> None:
    # Linear in-plane shift along Y per slice simulates gantry tilt shear
    spec = SyntheticCTSpec(shape=(4, 6, 5))
    positions = [(-20.0, -15.0 + 0.8 * k, -30.0 + 2.5 * k) for k in range(4)]
    write_mutated_ct_series(tmp_path, spec, slice_positions=positions)
    with pytest.raises(GeometryError, match="Non-collinear"):
        load_ct_series(tmp_path)


def test_reject_inconsistent_iop(tmp_path) -> None:
    def mut(datasets: list[Dataset]) -> None:
        datasets[1].ImageOrientationPatient = [0.0, 1.0, 0.0, 1.0, 0.0, 0.0]

    write_mutated_ct_series(tmp_path, mutator=mut)
    with pytest.raises(GeometryError, match="Inconsistent ImageOrientationPatient"):
        load_ct_series(tmp_path)


def test_reject_non_orthonormal_iop(tmp_path) -> None:
    def mut(datasets: list[Dataset]) -> None:
        for ds in datasets:
            ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.1, 1.0, 0.0]

    write_mutated_ct_series(tmp_path, mutator=mut)
    with pytest.raises(GeometryError, match="orthonormal"):
        load_ct_series(tmp_path)


def test_reject_inconsistent_pixel_spacing_rows_and_frame_of_reference(tmp_path) -> None:
    d1 = tmp_path / "ps"
    write_mutated_ct_series(
        d1,
        mutator=lambda dss: setattr(dss[1], "PixelSpacing", [DSfloat(1.0), DSfloat(1.0)]),
    )
    with pytest.raises(GeometryError, match="Inconsistent PixelSpacing"):
        load_ct_series(d1)

    d2 = tmp_path / "rows"
    write_mutated_ct_series(d2, mutator=lambda dss: setattr(dss[1], "Rows", 8))
    with pytest.raises(GeometryError, match="Inconsistent image dimensions"):
        load_ct_series(d2)

    d3 = tmp_path / "for"
    write_mutated_ct_series(
        d3,
        mutator=lambda dss: setattr(
            dss[1], "FrameOfReferenceUID", generate_uid(entropy_srcs=["other-for"])
        ),
    )
    with pytest.raises(GeometryError, match="Mixed FrameOfReferenceUID"):
        load_ct_series(d3)


@pytest.mark.parametrize(
    "attribute",
    [
        "ImagePositionPatient",
        "ImageOrientationPatient",
        "PixelSpacing",
        "RescaleSlope",
        "RescaleIntercept",
        "FrameOfReferenceUID",
    ],
)
def test_reject_missing_required_metadata(tmp_path, attribute: str) -> None:
    def mut(datasets: list[Dataset]) -> None:
        del datasets[2][attribute]

    write_mutated_ct_series(tmp_path, mutator=mut)
    with pytest.raises(MissingMetadataError) as exc_info:
        load_ct_series(tmp_path)
    assert exc_info.value.attribute == attribute
    assert exc_info.value.n_files == 1


def test_reject_mr_only_directory(tmp_path) -> None:
    def mut(datasets: list[Dataset]) -> None:
        for ds in datasets:
            ds.Modality = "MR"
            ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.4"

    write_mutated_ct_series(tmp_path, mutator=mut)
    with pytest.raises(SeriesSelectionError, match="No conventional CT"):
        load_ct_series(tmp_path)


def test_reject_enhanced_ct_and_multiframe(tmp_path) -> None:
    d1 = tmp_path / "enhanced"

    def make_enhanced(dss: list[Dataset]) -> None:
        for d in dss:
            d.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2.1"

    write_mutated_ct_series(d1, mutator=make_enhanced)
    with pytest.raises(SeriesSelectionError, match="Enhanced CT"):
        load_ct_series(d1)

    d2 = tmp_path / "frames"
    write_mutated_ct_series(d2, mutator=lambda dss: setattr(dss[0], "NumberOfFrames", 2))
    with pytest.raises(UnsupportedInputError, match="Multiframe"):
        load_ct_series(d2)


def test_reject_unsupported_pixel_and_rescale_attributes(tmp_path) -> None:
    # MONOCHROME1
    d1 = tmp_path / "mono1"
    write_mutated_ct_series(
        d1, mutator=lambda dss: setattr(dss[0], "PhotometricInterpretation", "MONOCHROME1")
    )
    with pytest.raises(UnsupportedInputError, match="MONOCHROME2"):
        load_ct_series(d1)

    # SamplesPerPixel = 3 (header validator check with matching in-memory metadata)
    datasets = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 4, 4)))
    datasets[0].SamplesPerPixel = 3
    with pytest.raises(UnsupportedInputError, match="SamplesPerPixel=1"):
        _validate_ct_headers(datasets, GeometryTolerance())

    # RescaleType = "MGML"
    d3 = tmp_path / "mgml"
    write_mutated_ct_series(d3, mutator=lambda dss: setattr(dss[0], "RescaleType", "MGML"))
    with pytest.raises(UnsupportedInputError, match="RescaleType"):
        load_ct_series(d3)

    # ModalityLUTSequence present
    d4 = tmp_path / "mlut"
    write_mutated_ct_series(
        d4, mutator=lambda dss: setattr(dss[0], "ModalityLUTSequence", Sequence([Dataset()]))
    )
    with pytest.raises(UnsupportedInputError, match="ModalityLUTSequence"):
        load_ct_series(d4)

    # Unsupported transfer syntax tested via header validator
    datasets_ts = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 4, 4)))
    datasets_ts[0].file_meta.TransferSyntaxUID = JPEGBaseline8Bit
    with pytest.raises(UnsupportedInputError, match="TransferSyntaxUID"):
        _validate_ct_headers(datasets_ts, GeometryTolerance())


def test_reject_single_slice_including_real_ct_small(tmp_path) -> None:
    d_syn = tmp_path / "syn_one"
    write_mutated_ct_series(d_syn, spec=SyntheticCTSpec(shape=(1, 4, 4)))
    with pytest.raises(GeometryError, match="At least two slices"):
        load_ct_series(d_syn)

    d_real = tmp_path / "real_one"
    copy_pydicom_ct_small(d_real)
    with pytest.raises(GeometryError, match="At least two slices"):
        load_ct_series(d_real)


def test_reject_empty_directory_and_corrupt_file_and_duplicate_instance(tmp_path) -> None:
    d_empty = tmp_path / "empty"
    d_empty.mkdir()
    with pytest.raises(SeriesSelectionError, match="none"):
        load_ct_series(d_empty)

    # Corrupt file truncated inside pixel data -> InputError on pixel decode
    d_corrupt = tmp_path / "corrupt"
    written_c = write_mutated_ct_series(d_corrupt)
    raw_bytes = written_c[1].read_bytes()
    written_c[1].write_bytes(raw_bytes[:-10])
    with pytest.raises(InputError, match="Failed to decode pixel data"):
        load_ct_series(d_corrupt)

    # Duplicate SOPInstanceUID via copied slice
    d_dup = tmp_path / "dup"
    written = write_mutated_ct_series(d_dup)
    shutil.copy2(written[0], d_dup / "copy_of_slice_0.dcm")
    with pytest.raises(InputError, match="duplicate instance"):
        load_ct_series(d_dup)


def test_non_dicom_file_is_skipped_and_reported(tmp_path) -> None:
    write_mutated_ct_series(tmp_path)
    (tmp_path / "notes.txt").write_text("harmless readme", encoding="utf-8")
    (tmp_path / ".DS_Store").write_bytes(b"\x00\x00")
    ct = load_ct_series(tmp_path)
    assert ct.image.geometry.shape == (4, 6, 5)


def test_two_ct_series_selection_and_mixed_ct_plus_mr_autoselect(tmp_path) -> None:
    # Two CT series -> SeriesSelectionError with 2 candidates; selecting one loads right values
    d_two = tmp_path / "two_ct"
    spec1 = SyntheticCTSpec(shape=(3, 4, 4), uid_seed=1)
    spec2 = SyntheticCTSpec(shape=(3, 4, 4), uid_seed=2)
    s1_vals = index_encoded_stored_values(spec1.shape)
    s2_vals = (s1_vals.astype(np.int32) + 1000).astype(np.int16)

    ds1 = build_synthetic_ct_datasets(spec1, stored_values=s1_vals)
    ds2 = build_synthetic_ct_datasets(spec2, stored_values=s2_vals)
    d_two.mkdir()
    for idx, ds in enumerate(ds1):
        ds.save_as(d_two / f"a_{idx}.dcm", enforce_file_format=True)
    for idx, ds in enumerate(ds2):
        ds.save_as(d_two / f"b_{idx}.dcm", enforce_file_format=True)

    with pytest.raises(SeriesSelectionError) as exc_info:
        load_ct_series(d_two)
    assert len(exc_info.value.candidates) == 2

    ct2 = load_ct_series(d_two, series=exc_info.value.candidates[1][:8])
    # Identify which series was selected by checking voxel [0,0,0]
    val0 = float(ct2.image.array[0, 0, 0])
    if ct2.series.series_instance_uid == str(ds2[0].SeriesInstanceUID):
        assert val0 == pytest.approx(1000.0 - 1024.0)
    else:
        assert val0 == pytest.approx(0.0 - 1024.0)

    # CT + MR in same directory -> CT auto-selected
    d_mixed = tmp_path / "mixed"
    d_mixed.mkdir()
    for idx, ds in enumerate(ds1):
        ds.save_as(d_mixed / f"ct_{idx}.dcm", enforce_file_format=True)
    for idx, ds in enumerate(ds2):
        ds.Modality = "MR"
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.4"
        ds.save_as(d_mixed / f"mr_{idx}.dcm", enforce_file_format=True)

    ct_auto = load_ct_series(d_mixed)
    assert ct_auto.series.modality == "CT"


def test_discovery_edge_cases_and_additional_findings(tmp_path) -> None:
    # Recursive discovery, DICOMDIR skip, no_series_uid skip, and find() errors
    from pynumbra.imaging import discover_dicom_series

    sub = tmp_path / "nested"
    write_mutated_ct_series(sub, spec=SyntheticCTSpec(shape=(3, 4, 4)))

    # Add DICOMDIR and file without SeriesInstanceUID
    dicomdir = Dataset()
    dicomdir.file_meta = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 2, 2)))[0].file_meta
    dicomdir.file_meta.MediaStorageSOPClassUID = UID("1.2.840.10008.1.3.10")
    dicomdir.SOPClassUID = UID("1.2.840.10008.1.3.10")
    dicomdir.save_as(tmp_path / "DICOMDIR", enforce_file_format=True)

    no_series = build_synthetic_ct_datasets(SyntheticCTSpec(shape=(2, 2, 2)))[0]
    del no_series["SeriesInstanceUID"]
    no_series.save_as(tmp_path / "no_series.dcm", enforce_file_format=True)

    disc = discover_dicom_series(tmp_path, recursive=True)
    reasons = {p.name: r for p, r in disc.skipped}
    assert reasons["DICOMDIR"] == "dicomdir"
    assert reasons["no_series.dcm"] == "no_series_uid"
    assert len(disc.series) == 1
    found = disc.find(disc.series[0].series_instance_uid)
    assert found.series_key == disc.series[0].series_key

    with pytest.raises(SeriesSelectionError, match="at least 6"):
        disc.find("abc")
    with pytest.raises(SeriesSelectionError, match="No discovered"):
        disc.find("ffffff")

    # PixelPaddingValue, SliceThickness mismatch, and InstanceNumber gap findings
    d_find = tmp_path / "findings"

    def add_findings(dss: list[Dataset]) -> None:
        for idx, d in enumerate(dss):
            d.PixelPaddingValue = -2000
            d.SliceThickness = DSfloat(5.0, auto_format=True)
            d.InstanceNumber = (idx + 1) * 2
            arr = d.pixel_array.copy()
            arr[0, 0] = -2000
            d.set_pixel_data(arr, "MONOCHROME2", 16, generate_instance_uid=False)

    write_mutated_ct_series(d_find, spec=SyntheticCTSpec(shape=(3, 4, 4)), mutator=add_findings)
    ct_f = load_ct_series(d_find)
    codes = {f.code for f in ct_f.findings}
    assert "pixel_padding_present" in codes
    assert "slice_thickness_differs_from_spacing" in codes
    assert "instance_number_gaps" in codes
    assert ct_f.padded_voxel_count == 3

    # Zero rescale slope and non-directory path errors
    d_zero = tmp_path / "zero_slope"
    write_mutated_ct_series(
        d_zero, mutator=lambda dss: setattr(dss[0], "RescaleSlope", DSfloat(0.0))
    )
    with pytest.raises(InputError, match="nonzero"):
        load_ct_series(d_zero)

    with pytest.raises(InputError, match="does not exist"):
        load_ct_series(tmp_path / "missing_dir")

    # BitsAllocated != 16 and PixelRepresentation not in (0, 1)
    d_bits = tmp_path / "bad_bits"
    write_mutated_ct_series(d_bits, mutator=lambda dss: setattr(dss[0], "BitsAllocated", 8))
    with pytest.raises(UnsupportedInputError, match="BitsAllocated=8"):
        load_ct_series(d_bits)

    d_prep = tmp_path / "bad_prep"
    write_mutated_ct_series(d_prep, mutator=lambda dss: setattr(dss[0], "PixelRepresentation", 2))
    with pytest.raises(UnsupportedInputError, match="PixelRepresentation=2"):
        load_ct_series(d_prep)

    # Malformed tag lengths and non-finite numeric values
    d_bad_len = tmp_path / "bad_ipp_len"
    write_mutated_ct_series(
        d_bad_len,
        mutator=lambda dss: setattr(dss[0], "ImagePositionPatient", [DSfloat(0.0), DSfloat(1.0)]),
    )
    with pytest.raises(InputError, match="3 elements"):
        load_ct_series(d_bad_len)

    # PixelPaddingRangeLimit and near-orthonormal IOP + inconsistent SliceThickness findings
    d_range = tmp_path / "pad_range"

    def add_range_and_ortho(dss: list[Dataset]) -> None:
        for idx, d in enumerate(dss):
            d.PixelPaddingValue = -2001
            d.PixelPaddingRangeLimit = -1999
            # Slight deviation 5e-5 (within default 1e-4 tol, above 1e-6 finding threshold)
            d.ImageOrientationPatient = [
                DSfloat(1.00005),
                DSfloat(0.0),
                DSfloat(0.0),
                DSfloat(0.0),
                DSfloat(1.0),
                DSfloat(0.0),
            ]
            d.SliceThickness = DSfloat(2.5 + 0.5 * idx, auto_format=True)

    write_mutated_ct_series(
        d_range, spec=SyntheticCTSpec(shape=(3, 4, 4)), mutator=add_range_and_ortho
    )
    ct_r = load_ct_series(d_range)
    r_codes = {f.code for f in ct_r.findings}
    assert "orientation_not_exactly_orthonormal" in r_codes
    assert "inconsistent_slice_thickness" in r_codes

    # Unreadable file during discovery triggers InputError rather than silent slice drop
    import os

    if hasattr(os, "geteuid") and os.geteuid() != 0:
        d_perm = tmp_path / "perm"
        written_p = write_mutated_ct_series(d_perm)
        written_p[0].chmod(0o000)
        try:
            with pytest.raises(InputError, match="unreadable"):
                load_ct_series(d_perm)
        finally:
            written_p[0].chmod(0o644)
