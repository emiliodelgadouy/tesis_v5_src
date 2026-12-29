"""Colab runtime helpers: fetch the PNG16 zip, extract images and tables, and smoke-test the pack.

On Colab the zip comes from the public GCS URL of 08. Locally, if that URL is missing, the zip of 06 is reused so the same checks can run.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import convert, gcs, splits, vindr

EXTRACT_MARKER = ".extract_complete"
COLAB_WORK = Path("/content/data_extracted")
LOCAL_WORK = vindr.DATA_DIR / "colab_data_extracted"
N_PIXEL_SAMPLE = 32
BIRADS_LABELS = [f"BI-RADS {k}" for k in range(1, 6)]
PACK_TABLES = (
    "images.csv",
    "boxes_1536.csv",
    "breast-level_annotations.csv",
    "finding_annotations.csv",
    "provenance.json",
    "manifest.parquet",
    "planmed_copias_mas_uno.csv",
    "official/breast-level_annotations.csv",
    "official/finding_annotations.csv",
    "official/metadata.csv",
    "official/LICENSE.txt",
)


def in_colab() -> bool:
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        return False


def zip_name(val_frac: float = splits.VAL_FRAC) -> str:
    return f"{splits.ROOT}_{splits.tag(val_frac)}.zip"


def default_uri(val_frac: float = splits.VAL_FRAC) -> str:
    return gcs.gcs_uri(Path(zip_name(val_frac)))


def work_dir() -> Path:
    return COLAB_WORK if in_colab() else LOCAL_WORK


def local_zip(val_frac: float = splits.VAL_FRAC) -> Path:
    return vindr.DATA_DIR / zip_name(val_frac)


def _sha1(path: Path) -> str:
    return hashlib.sha1(path.read_bytes()).hexdigest()


def runtime_info(path: Path | None = None) -> pd.Series:
    """Machine, disk and whether this kernel is Colab."""
    root = path or work_dir()
    root.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(root)
    gpu = ""
    try:
        import subprocess

        proc = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
        gpu = proc.stdout.strip() if proc.returncode == 0 else ""
    except FileNotFoundError:
        gpu = ""
    return pd.Series({
        "entorno": "Colab" if in_colab() else "local",
        "cwd": str(Path.cwd()),
        "directorio de trabajo": str(root),
        "disco libre (GB)": round(usage.free / 1e9, 1),
        "disco total (GB)": round(usage.total / 1e9, 1),
        "GPU": gpu or "ninguna",
        "CPU": os.cpu_count() or 0,
    }, name="valor").rename_axis("dato")


def ensure_disk(path: Path, needed_bytes: int) -> None:
    path.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(path).free
    if free < needed_bytes:
        raise convert.Incompatible(f"quedan {free / 1e9:.1f} GB libres en {path}, hacen falta {needed_bytes / 1e9:.1f} GB")


def resolve_zip(uri: str, dest: Path, fallback: Path | None = None) -> dict:
    """Public download on Colab; locally reuse `fallback` when the object is not published yet."""
    dest = Path(dest)
    fallback = Path(fallback) if fallback is not None else None
    head = gcs.public_head(uri)
    if head.get("http_status") == 200:
        needed = int(head["size_bytes"]) + 512 * 1024 * 1024
        ensure_disk(dest.parent, needed)
        result = gcs.download_public(uri, dest, expected_size=head["size_bytes"], expected_md5_b64=head.get("md5_b64") or None)
        result["url"] = head["url"]
        return result
    if not in_colab() and fallback is not None and fallback.is_file():
        info = gcs.local_zip_info(fallback)
        status = head.get("http_status")
        print(f"la URL pública responde {status if status is not None else 'sin respuesta'}: se usa el zip local {fallback}", flush=True)
        return {"status": "zip local", "path": str(fallback), "size_bytes": info["size_bytes"], "md5_b64": info["md5_b64"], "origen": "local", "url": head.get("url", uri)}
    gcs.verify_public_head(head)
    raise convert.Incompatible(f"no se pudo resolver el zip desde {uri}")


def extracted_bytes(zip_path: Path) -> int:
    with zipfile.ZipFile(zip_path) as zf:
        return sum(info.file_size for info in zf.infolist())


def extract_pack(zip_path: Path, extract_dir: Path) -> Path:
    """Extracts once into `extract_dir` and returns the pack root (`vindr_png16_1536`). A half extract without the marker is redone."""
    zip_path, extract_dir = Path(zip_path), Path(extract_dir)
    extract_dir.mkdir(parents=True, exist_ok=True)
    root = extract_dir / splits.ROOT
    marker = extract_dir / EXTRACT_MARKER
    stamp = f"{zip_path.name}\n{zip_path.stat().st_size}\n"
    if marker.is_file() and (root / "images.csv").is_file() and marker.read_text(encoding="utf-8") == stamp:
        print(f"el zip ya estaba extraído en {root}", flush=True)
        return root
    ensure_disk(extract_dir, extracted_bytes(zip_path) + 512 * 1024 * 1024)
    print(f"extrayendo {zip_path} hacia {extract_dir}", flush=True)
    if marker.exists():
        marker.unlink()
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(extract_dir)
    if not (root / "images.csv").is_file():
        raise convert.Incompatible(f"después de extraer falta {root / 'images.csv'}")
    marker.write_text(stamp, encoding="utf-8")
    return root


def load_pack(root: Path) -> dict:
    """Tables packed by 06: image index, boxes, split CSVs, provenance and the official copies."""
    root = Path(root)
    missing = [name for name in PACK_TABLES if not (root / name).is_file()]
    if missing:
        raise convert.Incompatible(f"faltan tablas en {root}: {', '.join(missing)}")
    images = pd.read_csv(root / "images.csv")
    boxes = pd.read_csv(root / "boxes_1536.csv")
    findings = pd.read_csv(root / "finding_annotations.csv")
    breasts = pd.read_csv(root / "breast-level_annotations.csv")
    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    return {"root": root, "images": images, "boxes": boxes, "findings": findings, "breasts": breasts, "provenance": provenance}


def split_summary(images: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in splits.SPLITS:
        part = images[images.split == split]
        rows.append({"split": split, "estudios": int(part.study_id.nunique()), "imágenes": int(len(part))})
    return pd.DataFrame(rows)


def pack_checks(pack: dict) -> pd.Series:
    """Counts that have to be 0, plus the known anomalies with their expected values handled by the notebook."""
    root, images, boxes, prov = pack["root"], pack["images"], pack["boxes"], pack["provenance"]
    png_missing = int((~images["png"].map(lambda rel: (root / rel).is_file())).sum())
    mask_missing = int((~images["mask"].map(lambda rel: (root / rel).is_file())).sum())
    n_png = sum(1 for _ in (root / "images").glob("*/*.png"))
    copies = pd.read_csv(root / "planmed_copias_mas_uno.csv", dtype=str)
    n_copy_pairs = int(copies.dropna(subset=["original"]).shape[0]) if "original" in copies.columns else 0
    two = images[images.study_id == splits.TWO_LCC_STUDY]
    counts = images.split.value_counts()
    studies = images.drop_duplicates("study_id").split.value_counts()
    expected_images = prov["n_images"]
    expected_studies = prov["n_studies"]
    sha_images = _sha1(root / "images.csv")
    sha_copies = _sha1(root / "planmed_copias_mas_uno.csv")
    sha_splits = {name: _sha1(root / name) for name in splits.OFFICIAL_SPLIT_CSVS}
    return pd.Series({
        "columnas de images.csv distintas de las de 06": int(list(images.columns) != splits.IMAGE_COLUMNS),
        "imágenes distintas de 20.000": int(len(images) != 20_000),
        "image_id repetidos": int(images.image_id.duplicated().sum()),
        "estudios distintos de 5.000": int(images.study_id.nunique() != 5_000),
        "estudios con otra cantidad de imágenes": int((images.groupby("study_id").size() != 4).sum()),
        "estudios en más de una partición": int((images.groupby("study_id").split.nunique() > 1).sum()),
        "conteos de imágenes distintos de provenance": int(any(int(counts.get(k, 0)) != int(v) for k, v in expected_images.items())),
        "conteos de estudios distintos de provenance": int(any(int(studies.get(k, 0)) != int(v) for k, v in expected_studies.items())),
        "SHA1 de images.csv distinto de provenance": int(sha_images != prov["images_csv_sha1"]),
        "SHA1 de copias + 1 distinto de provenance": int(sha_copies != prov["copies_csv_sha1"]),
        "SHA1 de CSV con split distinto de provenance": int(any(sha_splits[name] != prov["official_split_csvs_sha1"][name] for name in splits.OFFICIAL_SPLIT_CSVS)),
        "PNG que faltan en disco": png_missing,
        "máscaras que faltan en disco": mask_missing,
        "PNG en disco distintos de 40.000": int(n_png != 40_000),
        "cajas sin split": int(boxes["split"].isna().sum()) if "split" in boxes.columns else len(boxes),
        "pares de copias + 1 distintos de 52": int(n_copy_pairs != 52),
        "imágenes excluded distintas de 52": int((images.split == "excluded").sum() != 52),
        "mask_review distintas de 30": int(int(images.mask_review.sum()) != 30),
        "estudio de dos LCC ausente o fuera de validación": int(len(two) != 4 or set(two.split) != {"validation"} or set(two.laterality + two.view_position) != {"LCC", "RCC", "RMLO"}),
        "imágenes activas distintas de 19.948": int((images.split != "excluded").sum() != 19_948),
    }, name="n").rename_axis("chequeo")


def sample_rows(images: pd.DataFrame, n_per_device: int = 2, seed: int = splits.SEED) -> pd.DataFrame:
    """A few active images of each device, plus one of the two-LCC study, for the pixel smoke test and the figure."""
    active = images[images.split != "excluded"]
    picked = [part.sample(n=min(n_per_device, len(part)), random_state=seed) for _, part in active.groupby("device")]
    extra = active[active.study_id == splits.TWO_LCC_STUDY].head(1)
    out = pd.concat(picked + [extra], ignore_index=True).drop_duplicates("image_id")
    return out


def _read_u16(path: Path) -> np.ndarray | None:
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    return img


def pixel_checks(root: Path, rows: pd.DataFrame) -> pd.Series:
    """Geometry and intensity of a sample of extracted PNG16 and masks."""
    bad_shape = bad_dtype = bad_bg = bad_tissue = bad_mask = bad_wall = unread = 0
    for r in rows.itertuples():
        png = _read_u16(root / r.png)
        mask_png = _read_u16(root / r.mask)
        if png is None or mask_png is None:
            unread += 1
            continue
        mask = mask_png > 0
        if png.shape != (convert.PARAMS["side"], convert.PARAMS["side"]) or mask_png.shape != png.shape:
            bad_shape += 1
        if png.dtype != np.uint16 or mask_png.dtype != np.uint8:
            bad_dtype += 1
        if set(np.unique(mask_png)) - {0, 255}:
            bad_mask += 1
        if (png[~mask] != 0).any():
            bad_bg += 1
        if mask.any() and (png[mask] < 1).any():
            bad_tissue += 1
        _, detected, _ = convert.chest_wall_side(mask, None)
        if detected == "right":
            bad_wall += 1
    return pd.Series({
        "PNG o máscaras que no se pueden leer": unread,
        "forma distinta de 1536 x 1536": bad_shape,
        "tipo distinto de uint16 o uint8": bad_dtype,
        "máscara con valores distintos de 0 y 255": bad_mask,
        "fondo distinto de 0": bad_bg,
        "tejido en 0": bad_tissue,
        "pared torácica a la derecha": bad_wall,
    }, name="n").rename_axis("chequeo")


def loader_smoke(pack: dict) -> pd.Series:
    """What a training loader needs: active splits, both classes, paths that exist, and the two-LCC study flagged."""
    images, root = pack["images"], pack["root"]
    active = images[images.split != "excluded"].copy()
    active["path"] = active["png"].map(lambda rel: root / rel)
    active["cls"] = (active.birads >= 3).astype(int)
    missing = int((~active.path.map(lambda p: Path(p).is_file())).sum())
    splits_ok = {name: active[active.split == name] for name in splits.ACTIVE_SPLITS}
    overlap = 0
    ids = {name: set(frame.study_id) for name, frame in splits_ok.items()}
    for a, b in (("training", "validation"), ("training", "test"), ("validation", "test")):
        overlap += len(ids[a] & ids[b])
    one_class = sum(int(frame.cls.nunique() < 2) for frame in splits_ok.values())
    four_view_skip = int(splits.TWO_LCC_STUDY in set(active.study_id))
    return pd.Series({
        "imágenes activas": int(len(active)),
        "positivos BI-RADS 3 a 5": int(active.cls.sum()),
        "PNG activos que faltan": missing,
        "solapes de study_id entre particiones": overlap,
        "particiones con una sola clase": one_class,
        "estudio de dos LCC presente (el cargador de cuatro vistas lo saltea)": four_view_skip,
        "training": int(len(splits_ok["training"])),
        "validation": int(len(splits_ok["validation"])),
        "test": int(len(splits_ok["test"])),
    }, name="n").rename_axis("chequeo")


def loader_failures(summary: pd.Series) -> pd.Series:
    return pd.Series({
        "PNG activos que faltan": int(summary["PNG activos que faltan"]),
        "solapes de study_id entre particiones": int(summary["solapes de study_id entre particiones"]),
        "particiones con una sola clase": int(summary["particiones con una sola clase"]),
        "estudio de dos LCC ausente": int(summary["estudio de dos LCC presente (el cargador de cuatro vistas lo saltea)"] != 1),
        "training distinto de 12.768": int(summary["training"] != 12_768),
        "validation distinto de 3.192": int(summary["validation"] != 3_192),
        "test distinto de 3.988": int(summary["test"] != 3_988),
    }, name="n").rename_axis("chequeo")


def active_rows(images: pd.DataFrame) -> pd.DataFrame:
    """Images that belong to training, validation or test. The +1 copy studies stay out."""
    return images[images.split.isin(splits.ACTIVE_SPLITS)].copy()


def split_size_table(images: pd.DataFrame) -> pd.DataFrame:
    """Studies and images of every split, including excluded."""
    return split_summary(images).set_index("split")


def birads_by_split(images: pd.DataFrame) -> pd.DataFrame:
    """Breast BI-RADS counts of the active images, one row per split."""
    active = active_rows(images)
    return pd.crosstab(active.split, active.breast_birads).reindex(index=list(splits.ACTIVE_SPLITS), columns=BIRADS_LABELS).fillna(0).astype(int)


def device_by_split(images: pd.DataFrame) -> pd.DataFrame:
    """Device counts of the active images, one row per split."""
    active = active_rows(images)
    devices = sorted(active.device.unique())
    return pd.crosstab(active.split, active.device).reindex(index=list(splits.ACTIVE_SPLITS), columns=devices).fillna(0).astype(int)


def class_by_split(images: pd.DataFrame) -> pd.DataFrame:
    """Binary label used by the loader: BI-RADS 3 to 5 against BI-RADS 1 or 2."""
    active = active_rows(images)
    label = pd.Series(np.where(active.birads >= 3, "BI-RADS 3 a 5", "BI-RADS 1 o 2"), index=active.index, name="clase")
    return pd.crosstab(active.split, label).reindex(index=list(splits.ACTIVE_SPLITS), columns=["BI-RADS 1 o 2", "BI-RADS 3 a 5"]).fillna(0).astype(int)


def train_val_strata(images: pd.DataFrame) -> pd.DataFrame:
    """Study counts of training and validation by the strata of 06: device and highest BI-RADS of the study."""
    studies = active_rows(images).drop_duplicates("study_id")
    train_val = studies[studies.split.isin(["training", "validation"])]
    table = pd.crosstab([train_val.device, train_val.study_birads], train_val.split)
    return table.reindex(columns=["training", "validation"]).fillna(0).astype(int).rename_axis(index=["equipo", "BI-RADS del estudio"], columns="split")
