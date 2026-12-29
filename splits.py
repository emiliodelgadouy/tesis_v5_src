"""Final splits (training, validation, test) and the zip of the PNG16 dataset with its masks and CSVs.

Official training (without the Planmed +1 copy studies) is dealt into training and validation by study, stratified by device and the highest
BI-RADS of the study. Official test (without the +1 copy studies) stays test untouched for final evaluation."""

import hashlib
import io
import json
import time
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import convert, vindr
from .vindr import COPIES_CSV

OFFICIAL_FILES = ["breast-level_annotations.csv", "finding_annotations.csv", "metadata.csv", "LICENSE.txt"]
OFFICIAL_SPLIT_CSVS = ("breast-level_annotations.csv", "finding_annotations.csv")
SPLITS = ("training", "validation", "test", "excluded")
ACTIVE_SPLITS = ("training", "validation", "test")
VAL_FRAC = 0.2  # share of the official training studies dealt to validation; the rest stays training
VAL_SOURCE = "training"  # official split from which validation is carved out
STRATA = ["device", "study_birads"]
SEED = 0
ROOT = "vindr_png16_1536"  # top folder inside the zip
TWO_LCC_STUDY = "dbca9d28baa3207b3187c4d07dc81a80"  # two LCC and no LMLO: kept, a four-view loader has to skip it
IMAGE_COLUMNS = [
    "study_id", "image_id", "split", "split_official", "device", "manufacturer", "laterality", "view_position",
    "breast_birads", "birads", "study_birads", "breast_density", "density", "age",
    "flipped", "scale", "out_spacing_mm", "canvas_mask_frac", "mask_review", "copy_of", "png", "mask",
]


def tag(val_frac: float = VAL_FRAC) -> str:
    """Suffix of every output that depends on the split: `train_val<percentage>`."""
    return f"train_val{round(100 * val_frac)}"


def copy_pairs() -> pd.DataFrame:
    """Planmed images that are another image of the dataset + 1 (`copy`) and that image (`original`). Refuses a table with another schema or repeated ids."""
    if not COPIES_CSV.exists():
        raise convert.Incompatible(f"falta {COPIES_CSV}: se genera en 04 con pixels.save_copies")
    table = pd.read_csv(COPIES_CSV, dtype=str)
    if list(table.columns) != ["copy", "original"]:
        raise convert.Incompatible(f"{COPIES_CSV} tiene las columnas {list(table.columns)}, se esperaban copy y original")
    pairs = table.dropna(subset=["original"]).reset_index(drop=True)
    if table["copy"].duplicated().any() or pairs.original.duplicated().any() or set(pairs["copy"]) & set(pairs.original):
        raise convert.Incompatible(f"{COPIES_CSV} repite imágenes")
    return pairs


def copy_studies(base: pd.DataFrame) -> list[str]:
    """Studies that hold a +1 copy: all of them are excluded, their originals are kept."""
    return sorted(set(base.study_id[base.image_id.isin(copy_pairs()["copy"])]))


def training_images(base: pd.DataFrame, val_frac: float = VAL_FRAC, seed: int = SEED) -> list[str]:
    """The final training split: official training without the +1 copy studies and without validation. Also the only images that may fit anything (intensity bounds included)."""
    s = final_split(base, val_frac, seed)
    return sorted(s[s == "training"].index)


def studies(base: pd.DataFrame) -> pd.DataFrame:
    """One row per study: official split, device and the highest BI-RADS of its two breasts."""
    return base.groupby("study_id").agg(
        split_official=("split", "first"), device=("device", "first"), study_birads=("birads", "max"), n_images=("image_id", "size"),
    ).astype({"study_birads": int})


def deal(rows: pd.DataFrame, frac: float, seed: int = SEED) -> pd.Series:
    """True for the rows of the first part. Rows are shuffled within each stratum and dealt in turn with a counter that runs across strata,
    so every stratum gets `frac` of its rows up to one and the total up to rounding."""
    order = rows.assign(_r=np.random.default_rng(seed).random(len(rows))).sort_values(STRATA + ["_r"]).index
    k = np.arange(len(order))
    return pd.Series(np.floor((k + 1) * frac) > np.floor(k * frac), index=order).reindex(rows.index)


def assign_splits(base: pd.DataFrame, val_frac: float = VAL_FRAC, seed: int = SEED) -> pd.DataFrame:
    """`studies` with the final `split`: the +1 copy studies are excluded, `val_frac` of the remaining official training goes to validation, and the remaining official test stays test."""
    s = studies(base)
    s["split"] = s.split_official
    s.loc[copy_studies(base), "split"] = "excluded"
    train = s[s.split == "training"]
    s.loc[train.index, "split"] = np.where(deal(train, val_frac, seed), "validation", "training")
    s["split"] = pd.Categorical(s.split, SPLITS)
    return s


def final_split(base: pd.DataFrame, val_frac: float = VAL_FRAC, seed: int = SEED) -> pd.Series:
    """Final split of every image, indexed by image_id (what 03 and 05 use to fit on training and compare on validation)."""
    return base.study_id.map(assign_splits(base, val_frac, seed).split.astype(str)).set_axis(base.image_id).rename("split_final")


def image_table(base: pd.DataFrame, manifest: pd.DataFrame, study_splits: pd.DataFrame) -> pd.DataFrame:
    """One row per image for the zip: labels, device, final and official split, conversion facts and the PNG and mask paths inside the zip."""
    t = base.rename(columns={"split": "split_official"}).merge(study_splits[["split", "study_birads"]], left_on="study_id", right_index=True, how="left", validate="many_to_one")
    t = t.merge(manifest[["image_id", "flipped", "scale", "out_spacing_mm", "canvas_mask_frac", "mask_review"]], on="image_id", how="left", validate="one_to_one")
    t["copy_of"] = t.image_id.map(copy_pairs().set_index("copy").original)
    t["png"] = "images/" + t.study_id + "/" + t.image_id + ".png"
    t["mask"] = "images/" + t.study_id + "/" + t.image_id + "_mask.png"
    t = t.astype({"birads": "Int64", "density": "Int64", "age": "Int64"})
    return t[IMAGE_COLUMNS].sort_values(["split", "study_id", "image_id"], ignore_index=True)


def check(images: pd.DataFrame, source_dir: Path = convert.OUT_DIR) -> pd.Series:
    """Every rule the partition must meet, as counts that have to be 0; raises when one is not."""
    final = images.set_index("image_id").split
    pairs = copy_pairs()
    files = [p for r in images.itertuples() for p in convert.output_paths(r.study_id, r.image_id, source_dir)]
    result = pd.Series({
        "image_id repetidos": int(images.image_id.duplicated().sum()),
        "estudios en más de una partición": int((images.groupby("study_id").split.nunique() > 1).sum()),
        "copias + 1 que no quedaron excluidas": int((final.reindex(pairs["copy"]) != "excluded").sum()),
        "originales de una copia que quedaron excluidos": int((final.reindex(pairs.original) == "excluded").sum()),
        "imágenes sin split": int(images.split.isna().sum()),
        "imágenes sin PNG convertido en el manifest": int(images.scale.isna().sum()),
        "PNG o máscaras que faltan en disco": sum(not p.exists() for p in files),
        "imágenes de training o validación que no eran training oficial": int((images.split.isin(["training", "validation"]) & (images.split_official != "training")).sum()),
        "imágenes de test que no eran test oficial": int(((images.split == "test") & (images.split_official != "test")).sum()),
    }, name="n").rename_axis("chequeo")
    if result.any():
        raise convert.Incompatible("la partición no cumple: " + ", ".join(f"{k} ({v})" for k, v in result[result > 0].items()))
    return result


def keep(images: pd.DataFrame, path: Path) -> str:
    """Writes the image table the first time; later runs must reproduce the saved file byte for byte (every column), else it refuses."""
    text = images.to_csv(index=False)
    if path.exists():
        saved = path.read_text()
        if saved != text:
            old, new = pd.read_csv(io.StringIO(saved), dtype=str), pd.read_csv(io.StringIO(text), dtype=str)
            differ = [c for c in new.columns if c not in old.columns or len(old) != len(new) or not old[c].equals(new[c])]
            raise convert.Incompatible(f"{path} tiene otro contenido (columnas distintas: {', '.join(differ) or 'formato'}); usar otro nombre de salida")
        return "igual al guardado"
    path.write_text(text)
    return "escrito"


def official_with_split(csv_path: Path, images: pd.DataFrame) -> pd.DataFrame:
    """Copy of an official CSV with only its `split` column replaced by the final split; every other column and row order stays verbatim."""
    table = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    if "image_id" not in table.columns or "split" not in table.columns:
        raise convert.Incompatible(f"{csv_path} no tiene las columnas image_id y split")
    mapped = table["image_id"].map(images.set_index("image_id")["split"].astype(str))
    if mapped.isna().any():
        raise convert.Incompatible(f"{csv_path} tiene {int(mapped.isna().sum())} filas sin split en la tabla final")
    return table.assign(split=mapped)


def official_split_tables(images: pd.DataFrame, data_dir: Path = vindr.DATA_DIR) -> dict[str, pd.DataFrame]:
    """Both official annotation CSVs (`breast-level_annotations.csv` and `finding_annotations.csv`) with their `split` column updated."""
    return {name: official_with_split(data_dir / name, images) for name in OFFICIAL_SPLIT_CSVS}


def official_split_path(name: str, val_frac: float = VAL_FRAC, out_dir: Path = vindr.OUTPUT_DIR) -> Path:
    """Output path for a modified copy of an official CSV: `<out_dir>/<stem>_<tag>.csv`."""
    return out_dir / f"{Path(name).stem}_{tag(val_frac)}.csv"


def load_split_csvs(
    val_frac: float = VAL_FRAC, out_dir: Path = vindr.OUTPUT_DIR, include_excluded: bool = False, data_dir: Path = vindr.DATA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Loads the split-updated copies of the official CSVs produced in 06 (`base`, `findings`), with `split` as an ordered categorical."""
    ann_path = official_split_path("breast-level_annotations.csv", val_frac=val_frac, out_dir=out_dir)
    fnd_path = official_split_path("finding_annotations.csv", val_frac=val_frac, out_dir=out_dir)
    missing = [p for p in (ann_path, fnd_path) if not p.exists()]
    if missing:
        raise convert.Incompatible(f"faltan los CSV con split actualizado ({', '.join(str(p) for p in missing)}): correr 06_splits_and_zip.ipynb primero")
    base, findings = vindr.load_csvs(annotations_path=ann_path, findings_path=fnd_path, data_dir=data_dir)
    unknown = (set(base.split.dropna()) | set(findings.split.dropna())) - set(SPLITS)
    if unknown:
        raise convert.Incompatible(f"valores de split no reconocidos: {sorted(unknown)}")
    order = SPLITS if include_excluded else ACTIVE_SPLITS
    if not include_excluded:
        base = base[base.split != "excluded"].reset_index(drop=True)
        findings = findings[findings.split != "excluded"].reset_index(drop=True)
    base["split"] = pd.Categorical(base.split, categories=order, ordered=True)
    findings["split"] = pd.Categorical(findings.split, categories=order, ordered=True)
    return base, findings


def keep_official_splits(
    images: pd.DataFrame, val_frac: float = VAL_FRAC, out_dir: Path = vindr.OUTPUT_DIR, data_dir: Path = vindr.DATA_DIR,
) -> dict[str, tuple[Path, str]]:
    """Writes the modified copies of the official CSVs to `out_dir` without ever touching `data_dir`."""
    tables = official_split_tables(images, data_dir=data_dir)
    results = {}
    for name, table in tables.items():
        src, dst = (data_dir / name).resolve(), official_split_path(name, val_frac=val_frac, out_dir=out_dir).resolve()
        if dst == src or dst.parent == data_dir.resolve():
            raise convert.Incompatible(f"no se permite escribir en el directorio de CSV oficiales ({dst})")
        results[name] = (dst, keep(table, dst))
    return results


def _sha1(data: bytes) -> str:
    return hashlib.sha1(data).hexdigest()


def provenance(images: pd.DataFrame, manifest: pd.DataFrame, val_frac: float = VAL_FRAC, official_splits: dict[str, pd.DataFrame] | None = None) -> dict:
    """What the zip was built from: split configuration, conversion, copies table and image list, plus the known anomalies a loader has to handle."""
    prov = {
        "val_frac": val_frac, "val_source": VAL_SOURCE, "seed": SEED, "strata": STRATA,
        "convert_params_hash": sorted(manifest.params_hash.unique()), "convert_dir": str(convert.OUT_DIR),
        "copies_csv_sha1": _sha1(COPIES_CSV.read_bytes()),
        "images_csv_sha1": _sha1(images.to_csv(index=False).encode()),
        "n_images": images.split.value_counts().reindex(SPLITS, fill_value=0).astype(int).to_dict(),
        "n_studies": images.drop_duplicates("study_id").split.value_counts().reindex(SPLITS, fill_value=0).astype(int).to_dict(),
        "known_anomalies": {
            "two_lcc_study": {"study_id": TWO_LCC_STUDY, "split": str(images.split[images.study_id == TWO_LCC_STUDY].iloc[0]), "policy": "kept as is: two LCC of the left breast and no LMLO; a loader that needs exactly LCC, LMLO, RCC and RMLO has to skip this study"},
            "mask_review": {"n_images": int(images.mask_review.sum()), "policy": "kept as converted; the column mask_review flags them and the manual review is listed in output/mask_review.csv of the repository"},
            "plus_one_copies": {"n_images": int((images.split == "excluded").sum()), "policy": "split excluded, copy_of gives the original, which keeps its own label"},
        },
    }
    if official_splits is not None:
        prov["official_split_csvs_sha1"] = {name: _sha1(df.to_csv(index=False).encode()) for name, df in official_splits.items()}
    return prov


def zip_contents(
    images: pd.DataFrame, boxes: pd.DataFrame, prov: dict, source_dir: Path = convert.OUT_DIR,
    data_dir: Path = vindr.DATA_DIR, official_splits: dict[str, pd.DataFrame] | None = None,
) -> dict[str, Path | bytes]:
    """{name inside the zip: source file or bytes}: the tables, updated official CSV copies, provenance, untouched official CSVs and every PNG with its mask."""
    split_csvs = official_splits if official_splits is not None else official_split_tables(images, data_dir=data_dir)
    files = {
        "images.csv": images.to_csv(index=False).encode(),
        "boxes_1536.csv": box_table(boxes, images).to_csv(index=False).encode(),
        **{name: df.to_csv(index=False).encode() for name, df in split_csvs.items()},
        "provenance.json": json.dumps(prov, indent=2, ensure_ascii=False).encode(),
        "manifest.parquet": source_dir / "manifest.parquet",
        "planmed_copias_mas_uno.csv": COPIES_CSV,
        **{f"official/{name}": data_dir / name for name in OFFICIAL_FILES},
    }
    for r in images.itertuples():
        files[r.png], files[r.mask] = convert.output_paths(r.study_id, r.image_id, source_dir)
    return {f"{ROOT}/{name}": src for name, src in files.items()}


def box_table(boxes: pd.DataFrame, images: pd.DataFrame) -> pd.DataFrame:
    """`boxes_1536.csv` of `convert` with the final split of each box's image next to the official one."""
    return boxes.rename(columns={"split": "split_official"}).merge(images[["image_id", "split"]], on="image_id", how="left", validate="many_to_one")


def write_zip(files: dict[str, Path | bytes], path: Path) -> None:
    """PNG stored as is (already compressed), the rest deflated. Written to `.part` and renamed at the end; an existing zip is never replaced."""
    if path.exists():
        raise FileExistsError(f"{path} already exists; use another name")
    part = path.with_name(path.name + ".part")
    t0, total = time.time(), 0
    with zipfile.ZipFile(part, "w", allowZip64=True) as zf:
        for i, (name, src) in enumerate(files.items(), 1):
            method = zipfile.ZIP_STORED if name.endswith(".png") else zipfile.ZIP_DEFLATED
            if isinstance(src, bytes):
                zf.writestr(name, src, compress_type=method)
                total += len(src)
            else:
                zf.write(src, name, compress_type=method)
                total += src.stat().st_size
            if i % 5000 == 0:
                print(f"{i}/{len(files)} archivos  {total / 1e9:.1f} GB  {total / 1e6 / (time.time() - t0):.0f} MB/s", flush=True)
    part.rename(path)
    print(f"listo: {path} ({path.stat().st_size / 1e9:.2f} GB) en {(time.time() - t0) / 60:.1f} min")


def verify_zip(files: dict[str, Path | bytes], path: Path, n_sample: int = 200, seed: int = SEED) -> pd.Series:
    """Every expected name with its size and nothing else; the tables, provenance, manifest and official files equal to their source by content (CRC-32);
    `n_sample` PNG decoded from the zip equal to their source. Raises when any check fails."""
    expected = {name: len(src) if isinstance(src, bytes) else src.stat().st_size for name, src in files.items()}
    small = [n for n in files if not n.endswith(".png")]
    sample = np.random.default_rng(seed).choice(sorted(n for n in files if n.endswith(".png")), n_sample, replace=False)
    with zipfile.ZipFile(path) as zf:
        infos = {i.filename: i for i in zf.infolist()}
        crc_differ = sum(n in infos and infos[n].CRC != zlib.crc32(files[n] if isinstance(files[n], bytes) else files[n].read_bytes()) for n in small)
        same = sum(np.array_equal(cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_UNCHANGED), cv2.imread(str(files[n]), cv2.IMREAD_UNCHANGED)) for n in sample)
    result = pd.Series({
        "archivos esperados": len(expected),
        "archivos en el zip": len(infos),
        "faltantes": len(expected.keys() - infos.keys()),
        "sobrantes": len(infos.keys() - expected.keys()),
        "con otro tamaño": sum(infos[n].file_size != size for n, size in expected.items() if n in infos),
        "tablas y archivos chicos comparados por contenido": len(small),
        "tablas y archivos chicos con otro contenido": int(crc_differ),
        "PNG releídos del zip": n_sample,
        "PNG idénticos a su fuente": int(same),
        "GB del zip": round(path.stat().st_size / 1e9, 2),
    }, name="n").rename_axis("chequeo")
    failed = result[["faltantes", "sobrantes", "con otro tamaño", "tablas y archivos chicos con otro contenido"]].any() or same != n_sample or len(infos) != len(expected)
    if failed:
        raise convert.Incompatible(f"{path} no coincide con lo esperado: {result.to_dict()}; escribir otro zip con otro nombre")
    return result
