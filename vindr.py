"""VinDr-Mammo paths, official CSVs and DICOM header reading (no pixel data)."""

import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

# VinDr UIDs are 32-hex hashes, not valid DICOM UIDs.
pydicom.config.settings.reading_validation_mode = pydicom.config.IGNORE

DATA_DIR = Path("/media/emilio/data")
DICOM_DIR = DATA_DIR / "images"  # read only
_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = _ROOT / "pipeline" if (_ROOT / "pipeline").is_dir() else _ROOT  # Colab clone has no pipeline/ folder
OUTPUT_DIR = PIPELINE_DIR / "output"
COPIES_CSV = OUTPUT_DIR / "planmed_copias_mas_uno.csv"  # written by `pixels.save_copies` in 04: `copy`, `original` (empty when none)

NUMERIC_TAGS = [
    "Rows", "Columns", "BitsAllocated", "BitsStored", "HighBit", "PixelRepresentation", "SamplesPerPixel", "NumberOfFrames",
    "RescaleSlope", "RescaleIntercept", "WindowCenter", "WindowWidth", "PixelPaddingValue", "PixelPaddingRangeLimit",
    "SmallestImagePixelValue", "LargestImagePixelValue", "BodyPartThickness", "CompressionForce", "KVP", "Exposure",
    "XRayTubeCurrent", "ExposureTime", "OrganDose", "EntranceDoseInmGy", "RelativeXRayExposure",
]
TEXT_TAGS = [
    "Manufacturer", "ManufacturerModelName", "SoftwareVersions", "PresentationIntentType", "PhotometricInterpretation",
    "PresentationLUTShape", "VOILUTFunction", "WindowCenterWidthExplanation", "LossyImageCompression", "ImageLaterality",
    "ViewPosition", "PatientAge", "PatientSex", "AnodeTargetMaterial", "FilterMaterial", "DetectorType", "BurnedInAnnotation",
    "BreastImplantPresent", "SOPClassUID", "Modality", "BodyPartExamined", "ImageType", "SpecificCharacterSet",
    "PixelAspectRatio", "RescaleType", "QualityControlImage", "ImplementationVersionName", "ImplementationClassUID",
    "SourceApplicationEntityTitle",
]
_BINARY_VRS = {"OB", "OW", "OF", "OD", "OL", "OV", "UN"}


def load_csvs(annotations_path: Path | None = None, findings_path: Path | None = None, data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per image from the CSVs (`base`) and the finding annotations (`findings`); defaults to the official CSVs in `data_dir`."""
    annotations = pd.read_csv(annotations_path or (data_dir / "breast-level_annotations.csv"))
    findings = pd.read_csv(findings_path or (data_dir / "finding_annotations.csv"))
    meta = pd.read_csv(data_dir / "metadata.csv").drop(columns=["SOP Instance UID.1"])
    meta = meta.rename(columns={c: ("image_id" if c == "SOP Instance UID" else "meta_" + c) for c in meta.columns})
    base = annotations.merge(meta, on="image_id", how="left")
    base["birads"] = base.breast_birads.str.extract(r"(\d)", expand=False).astype(float)
    base["density"] = base.breast_density.str.extract(r"DENSITY ([A-D])", expand=False).map({"A": 1, "B": 2, "C": 3, "D": 4})
    base["device"] = base["meta_Manufacturer's Model Name"]
    base["manufacturer"] = base.meta_Manufacturer.str.split().str[0].str.upper()
    # IMS writes "0Y" or "000Y" when the age is unknown.
    base["age"] = pd.to_numeric(base["meta_Patient's Age"].str.extract(r"(\d+)", expand=False), errors="coerce").where(lambda a: a > 0)
    base["view_full"] = base.laterality + base.view_position
    return base, findings


def dicom_paths() -> list[Path]:
    return sorted(DICOM_DIR.glob("*/*.dicom"))


def _text(value):
    if value is None:
        return None
    if isinstance(value, pydicom.uid.UID):
        value = value.name
    text = str(value).strip()
    return text or None


def _floats(value) -> list[float]:
    if value is None or value == "":
        return []
    if isinstance(value, (pydicom.multival.MultiValue, list, tuple)):
        return [float(x) for x in value]
    return [float(value)]


def dump_dataset(ds) -> dict:
    """Every element except PixelData. Binary values and lists longer than 32 are summarized."""
    out = {}
    for el in ds:
        if el.tag == 0x7FE00010:
            continue
        key = el.keyword or f"({el.tag.group:04X},{el.tag.element:04X})"
        v = el.value
        if el.VR == "SQ":
            out[key] = [dump_dataset(item) for item in v]
        elif el.VR in _BINARY_VRS or (isinstance(v, (list, pydicom.multival.MultiValue)) and len(v) > 32):
            out[key] = f"<{el.VR}, {len(v) if v is not None else 0} values>"
        elif isinstance(v, (list, pydicom.multival.MultiValue)):
            out[key] = [str(x) for x in v]
        else:
            out[key] = _text(v)
    return out


def header_fields(ds) -> dict:
    row = {}
    for tag in NUMERIC_TAGS:
        values = _floats(ds.get(tag))
        row[tag] = values[0] if values else None
    meta = ds.file_meta
    for tag in TEXT_TAGS:
        value = ds.get(tag)
        row[tag] = _text(value if value is not None else meta.get(tag))
    centers, widths = _floats(ds.get("WindowCenter")), _floats(ds.get("WindowWidth"))
    row["windows_json"] = json.dumps({"center": centers, "width": widths})
    row["n_windows"] = len(centers)
    luts = []
    for item in ds.get("VOILUTSequence") or []:
        data = item.get("LUTData")
        data = np.frombuffer(data, "<u2") if isinstance(data, bytes) else np.asarray(data)
        data = data.astype(np.int64)
        luts.append({
            "descriptor": [int(x) for x in item.LUTDescriptor],
            "explanation": _text(item.get("LUTExplanation")),
            "sha": hashlib.sha1(data.tobytes()).hexdigest()[:16],
        })
    row["n_voi_lut"] = len(luts)
    row["voi_luts_json"] = json.dumps(luts)
    row["transfer_syntax"] = meta.TransferSyntaxUID.name if "TransferSyntaxUID" in meta else None
    for tag in ("ImagerPixelSpacing", "PixelSpacing"):
        spacing = ds.get(tag)
        row[f"{tag}_row_mm"] = float(spacing[0]) if spacing else None
        row[f"{tag}_col_mm"] = float(spacing[1]) if spacing else None
    return row


def header_dump(ds) -> dict:
    """The full header (file meta included) as JSON, plus which tags it has."""
    dumped = {**dump_dataset(ds.file_meta), **dump_dataset(ds)}
    return {
        "header_json": json.dumps(dumped, ensure_ascii=False),
        "tags_present": " ".join(sorted(dumped)),
        "n_elements": len(dumped),
        "n_private": int(sum(el.tag.is_private for el in ds)),
    }


def read_header(path: Path) -> dict:
    ds = pydicom.dcmread(path, stop_before_pixels=True)
    return {"study_id": path.parent.name, "image_id": path.stem, "file_bytes": path.stat().st_size, **header_fields(ds), **header_dump(ds)}


def read_voi_luts(path: Path) -> tuple[np.ndarray, int, list[tuple[str, np.ndarray, int, int]]]:
    """Raw pixels, `BitsStored` and each VOI LUT as `(explanation, lut_array, first_mapped, n_bits)`."""
    ds = pydicom.dcmread(path)
    luts = []
    for item in ds.get("VOILUTSequence") or []:
        _, first_mapped, n_bits = [int(x) for x in item.LUTDescriptor]
        data = item.LUTData
        lut = np.frombuffer(data, "<u2").astype(np.int64) if isinstance(data, bytes) else np.asarray(data, dtype=np.int64)
        luts.append((_text(item.get("LUTExplanation")) or "VOI LUT", lut, first_mapped, n_bits))
    return ds.pixel_array, int(ds.BitsStored), luts


def read_headers(paths: list[Path], n_workers: int = 8) -> pd.DataFrame:
    with mp.get_context("fork").Pool(n_workers) as pool:
        rows = pool.map(read_header, paths, chunksize=32)
    return pd.DataFrame(rows)


def counts(s: pd.Series, label: str) -> pd.DataFrame:
    """Value counts of `s` with their percentage, indexed by `label`."""
    n = s.value_counts()
    return pd.DataFrame({"n": n, "%": (100 * n / n.sum()).round(2)}).rename_axis(label)


def uniques(s: pd.Series, n: int = 6) -> list:
    v = sorted(x.item() if isinstance(x, np.generic) else x for x in pd.unique(s.dropna()))
    return v[:n] + (["…"] if len(v) > n else [])
