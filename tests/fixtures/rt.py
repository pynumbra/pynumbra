# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence as DicomSequence
from pydicom.uid import UID, ExplicitVRLittleEndian, generate_uid
from pydicom.valuerep import DSfloat

from pynumbra.core import SpatialGeometry
from pynumbra.imaging.rt import (
    RTDOSE_SOP_CLASS_UID,
    RTPLAN_SOP_CLASS_UID,
    RTSTRUCT_SOP_CLASS_UID,
)


def _base_rt_dataset(sop_class_uid: str, modality: str, uid_seed: str) -> Dataset:
    sop_uid = generate_uid(entropy_srcs=["pynumbra-rt-fixture", uid_seed, "sop"])
    study_uid = generate_uid(entropy_srcs=["pynumbra-rt-fixture", uid_seed, "study"])
    series_uid = generate_uid(entropy_srcs=["pynumbra-rt-fixture", uid_seed, "series"])

    fm = FileMetaDataset()
    fm.MediaStorageSOPClassUID = UID(sop_class_uid)
    fm.MediaStorageSOPInstanceUID = UID(sop_uid)
    fm.TransferSyntaxUID = ExplicitVRLittleEndian
    fm.ImplementationClassUID = UID(generate_uid(entropy_srcs=["pynumbra-rt-fixture", "impl"]))

    ds = Dataset()
    ds.file_meta = fm
    ds.SOPClassUID = UID(sop_class_uid)
    ds.SOPInstanceUID = UID(sop_uid)
    ds.StudyInstanceUID = UID(study_uid)
    ds.SeriesInstanceUID = UID(series_uid)
    ds.Modality = modality
    ds.PatientName = "SYNTHETIC^RT"
    ds.PatientID = "SYNTHETIC_RT"
    return ds


def build_synthetic_rtdose(
    dose_gy: NDArray[np.float64],
    *,
    pixel_spacing: tuple[float, float] = (1.0, 1.0),
    slice_spacing: float = 2.5,
    origin: tuple[float, float, float] = (-10.0, -10.0, 0.0),
    row_direction: tuple[float, float, float] = (1.0, 0.0, 0.0),
    column_direction: tuple[float, float, float] = (0.0, 1.0, 0.0),
    dose_grid_scaling: float = 0.01,
    frame_of_reference_uid: str | None = None,
    offsets: Sequence[float] | None = None,
    uid_seed: str = "dose0",
) -> Dataset:
    n_frames, rows, cols = dose_gy.shape
    ds = _base_rt_dataset(RTDOSE_SOP_CLASS_UID, "RTDOSE", uid_seed)
    for_uid = frame_of_reference_uid or generate_uid(
        entropy_srcs=["pynumbra-rt-fixture", "shared-frame"]
    )
    ds.FrameOfReferenceUID = UID(for_uid)
    ds.DoseUnits = "GY"
    ds.DoseType = "PHYSICAL"
    ds.DoseSummationType = "PLAN"
    ds.DoseGridScaling = DSfloat(dose_grid_scaling, auto_format=True)

    ds.Rows = rows
    ds.Columns = cols
    ds.NumberOfFrames = n_frames
    ds.PixelSpacing = [DSfloat(pixel_spacing[0]), DSfloat(pixel_spacing[1])]
    ds.ImageOrientationPatient = [DSfloat(v) for v in (*row_direction, *column_direction)]
    ds.ImagePositionPatient = [DSfloat(v) for v in origin]
    frame_offsets = (
        [float(v) for v in offsets]
        if offsets is not None
        else [float(k * slice_spacing) for k in range(n_frames)]
    )
    ds.GridFrameOffsetVector = [DSfloat(v, auto_format=True) for v in frame_offsets]

    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0

    stored = np.rint(dose_gy / dose_grid_scaling).astype(np.uint16)
    ds.PixelData = stored.tobytes()
    return ds


def rect_contour_lps(
    geom: SpatialGeometry,
    slice_index: int,
    j_bounds: tuple[float, float],
    i_bounds: tuple[float, float],
) -> NDArray[np.float64]:
    j0, j1 = j_bounds
    i0, i1 = i_bounds
    corners_idx = np.array(
        [
            [slice_index, j0, i0],
            [slice_index, j0, i1],
            [slice_index, j1, i1],
            [slice_index, j1, i0],
        ],
        dtype=np.float64,
    )
    return geom.index_to_world(corners_idx)


def build_synthetic_rtstruct(
    rois: Sequence[tuple[int, str, str, Sequence[NDArray[np.float64]]]],
    *,
    frame_of_reference_uid: str | None = None,
    uid_seed: str = "struct0",
) -> Dataset:
    ds = _base_rt_dataset(RTSTRUCT_SOP_CLASS_UID, "RTSTRUCT", uid_seed)
    for_uid = frame_of_reference_uid or generate_uid(
        entropy_srcs=["pynumbra-rt-fixture", "shared-frame"]
    )
    ds.FrameOfReferenceUID = UID(for_uid)
    ds.StructureSetLabel = "SYNTHETIC_SET"

    roi_items: list[Dataset] = []
    obs_items: list[Dataset] = []
    contour_items: list[Dataset] = []

    for roi_num, name, interp_type, polygons in rois:
        roi_ds = Dataset()
        roi_ds.ROINumber = roi_num
        roi_ds.ROIName = name
        roi_ds.ReferencedFrameOfReferenceUID = UID(for_uid)
        roi_items.append(roi_ds)

        obs_ds = Dataset()
        obs_ds.ObservationNumber = roi_num
        obs_ds.ReferencedROINumber = roi_num
        obs_ds.RTROIInterpretedType = interp_type
        obs_items.append(obs_ds)

        rc_ds = Dataset()
        rc_ds.ReferencedROINumber = roi_num
        rc_ds.ROIDisplayColor = [255, 0, 0]
        c_seq: list[Dataset] = []
        for poly in polygons:
            c_ds = Dataset()
            c_ds.ContourGeometricType = "CLOSED_PLANAR"
            c_ds.NumberOfContourPoints = int(poly.shape[0])
            c_ds.ContourData = [DSfloat(float(v), auto_format=True) for v in poly.ravel()]
            c_seq.append(c_ds)
        rc_ds.ContourSequence = DicomSequence(c_seq)
        contour_items.append(rc_ds)

    ds.StructureSetROISequence = DicomSequence(roi_items)
    ds.RTROIObservationsSequence = DicomSequence(obs_items)
    ds.ROIContourSequence = DicomSequence(contour_items)
    return ds


def build_synthetic_rtplan(
    *,
    n_fractions: int = 30,
    prescription_gy: float = 60.0,
    frame_of_reference_uid: str | None = None,
    uid_seed: str = "plan0",
) -> Dataset:
    ds = _base_rt_dataset(RTPLAN_SOP_CLASS_UID, "RTPLAN", uid_seed)
    for_uid = frame_of_reference_uid or generate_uid(
        entropy_srcs=["pynumbra-rt-fixture", "shared-frame"]
    )
    ds.FrameOfReferenceUID = UID(for_uid)
    ds.RTPlanLabel = "SYNTHETIC_PLAN"
    ds.RTPlanGeometry = "PATIENT"

    dr = Dataset()
    dr.DoseReferenceNumber = 1
    dr.TargetPrescriptionDose = DSfloat(prescription_gy, auto_format=True)
    ds.DoseReferenceSequence = DicomSequence([dr])

    rb1 = Dataset()
    rb1.ReferencedBeamNumber = 1
    rb1.BeamMeterset = DSfloat(250.0, auto_format=True)
    rb2 = Dataset()
    rb2.ReferencedBeamNumber = 2
    rb2.BeamMeterset = DSfloat(310.5, auto_format=True)

    fg = Dataset()
    fg.FractionGroupNumber = 1
    fg.NumberOfFractionsPlanned = n_fractions
    fg.NumberOfBeams = 2
    fg.ReferencedBeamSequence = DicomSequence([rb1, rb2])
    ds.FractionGroupSequence = DicomSequence([fg])

    beams: list[Dataset] = []
    for num in (1, 2):
        b = Dataset()
        b.BeamNumber = num
        b.BeamType = "DYNAMIC"
        b.RadiationType = "PHOTON"
        b.TreatmentDeliveryType = "TREATMENT"
        b.NumberOfControlPoints = 180
        beams.append(b)
    ds.BeamSequence = DicomSequence(beams)
    return ds


def save_rt_dataset(ds: Dataset, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(path, enforce_file_format=True)
    return path
