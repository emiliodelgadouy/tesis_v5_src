"""Carga del dataset PNG16 y de las particiones finales de TesisV5.

Admite tres origenes (segun ``CONFIG["DATASET"]``):
1. Carpeta ya descomprimida del zip (``DATA_DIR`` con ``images.csv`` e ``images/``).
2. Archivo zip local o URL/GCS (``ZIP_PATH`` / ``ZIP_URL``), extraido una sola vez en ``EXTRACT_DIR``.
3. Salida local del pipeline (``PNG_DIR`` como ``/media/emilio/data/png16_1536`` y ``SPLITS_CSV`` como ``pipeline/output/splits_images_train_val20.csv``).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.dataset.target import DEFAULT_LABEL, LABEL_SCHEMES, apply_label_scheme

_EXTRACT_MARKER = ".extract_complete"
_ZIP_ROOT = "vindr_png16_1536"
_PARALLEL_MIN_BYTES = 64 * 1024 * 1024
_PARALLEL_PARTS = 8


def _gcs_to_https(uri: str) -> str:
    return "https://storage.googleapis.com/" + uri[len("gs://") :] if uri.startswith("gs://") else uri


def _download_curl_parallel(url: str, dest: Path, *, parts: int = _PARALLEL_PARTS) -> bool:
    """Descarga en paralelo por rangos HTTP (aprovecha objetos no compuestos en GCS con Accept-Ranges: bytes)."""
    import requests

    curl = shutil.which("curl")
    if curl is None:
        return False
    try:
        head = requests.head(url, timeout=30, allow_redirects=True)
        head.raise_for_status()
        size = int(head.headers.get("content-length") or 0)
        accept = head.headers.get("accept-ranges", "").lower()
    except Exception:
        return False
    if size < _PARALLEL_MIN_BYTES or accept != "bytes":
        return False

    chunk = size // parts
    ranges = [(i * chunk, size - 1 if i == parts - 1 else (i + 1) * chunk - 1) for i in range(parts)]
    parts_dir = dest.parent / (dest.name + ".parts")
    shutil.rmtree(parts_dir, ignore_errors=True)
    parts_dir.mkdir(parents=True, exist_ok=True)
    print(f"[dataset] descarga paralela {parts}x ({size / 1e9:.2f} GB)", flush=True)
    procs: list[tuple[subprocess.Popen, Path, int]] = []
    try:
        for idx, (start, end) in enumerate(ranges):
            part = parts_dir / f"{idx:02d}"
            proc = subprocess.Popen(
                [curl, "-L", "--fail", "--retry", "5", "--retry-delay", "2", "-s", "-S", "-r", f"{start}-{end}", "-o", str(part), url]
            )
            procs.append((proc, part, end - start + 1))
        for proc, part, expected in procs:
            if proc.wait() != 0 or not part.is_file() or part.stat().st_size != expected:
                return False
        with dest.open("wb") as out:
            for _, part, _ in procs:
                with part.open("rb") as handle:
                    shutil.copyfileobj(handle, out, 8 * 1024 * 1024)
        return dest.stat().st_size == size
    finally:
        for proc, _, _ in procs:
            if proc.poll() is None:
                proc.kill()
        shutil.rmtree(parts_dir, ignore_errors=True)


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    https_url = _gcs_to_https(url)
    partial = dest.with_name(dest.name + ".partial")
    partial.unlink(missing_ok=True)
    print(f"[dataset] descargando {https_url} -> {dest}", flush=True)
    if not _download_curl_parallel(https_url, partial):
        curl = shutil.which("curl")
        if curl is not None:
            subprocess.run([curl, "-L", "--fail", "--retry", "5", "--retry-delay", "2", "--progress-bar", "-o", str(partial), https_url], check=True)
        else:
            import requests

            with requests.get(https_url, stream=True, timeout=60) as resp:
                resp.raise_for_status()
                with partial.open("wb") as handle:
                    for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
    partial.replace(dest)
    return dest


def _extract_zip(zip_path: Path, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    marker = extract_dir / _EXTRACT_MARKER
    if not marker.is_file():
        print(f"[dataset] extrayendo {zip_path} -> {extract_dir}", flush=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        marker.write_text(f"{zip_path.name}\n", encoding="utf-8")
    root = extract_dir / _ZIP_ROOT
    return root if (root / "images.csv").is_file() else extract_dir


def _resolve_source(dataset_cfg: dict[str, Any]) -> tuple[pd.DataFrame, Path, bool]:
    """Devuelve ``(tabla, base_dir_imagenes, desde_zip)``.

    Prioriza fuentes ya descomprimidas en disco (``DATA_DIR`` o ``PNG_DIR`` + ``SPLITS_CSV``)
    para no duplicar 14 GB extrayendo el zip cuando el dataset local ya existe.
    """
    data_dir_raw = dataset_cfg.get("DATA_DIR")
    if data_dir_raw:
        data_dir = Path(data_dir_raw).expanduser().resolve()
        if (data_dir / _ZIP_ROOT / "images.csv").is_file():
            data_dir = data_dir / _ZIP_ROOT
        if (data_dir / "images.csv").is_file():
            return pd.read_csv(data_dir / "images.csv"), data_dir, True

    splits_csv = Path(dataset_cfg.get("SPLITS_CSV", "pipeline/output/splits_images_train_val20.csv")).expanduser().resolve()
    png_dir = Path(dataset_cfg.get("PNG_DIR", "/media/emilio/data/png16_1536")).expanduser().resolve()
    if splits_csv.is_file() and png_dir.is_dir():
        return pd.read_csv(splits_csv), png_dir, False

    zip_path_raw = dataset_cfg.get("ZIP_PATH")
    zip_url = dataset_cfg.get("ZIP_URL")
    extract_dir = Path(dataset_cfg.get("EXTRACT_DIR", "data_extracted")).expanduser().resolve()
    if zip_url and not (zip_path_raw and Path(zip_path_raw).expanduser().is_file()):
        target_zip = Path(zip_path_raw).expanduser() if zip_path_raw else extract_dir / f"{_ZIP_ROOT}.zip"
        if not target_zip.is_file():
            _download_file(str(zip_url), target_zip)
        zip_path_raw = str(target_zip)
    if zip_path_raw:
        zip_path = Path(zip_path_raw).expanduser().resolve()
        if zip_path.is_file():
            root = _extract_zip(zip_path, extract_dir)
            return pd.read_csv(root / "images.csv"), root, True

    raise FileNotFoundError(
        f"No se encontro el dataset de TesisV5. Configura DATASET['DATA_DIR'], DATASET['ZIP_PATH'] o "
        f"monta {png_dir} y genera {splits_csv} corriendo pipeline/06_splits_and_zip.ipynb."
    )


def prepare_dataset(config: dict[str, Any]) -> pd.DataFrame:
    """Carga ``images.csv`` (o ``splits_images_*.csv``), descarta ``excluded`` y arma rutas y ``cls``."""
    dataset_cfg = dict(config.get("DATASET") or {})
    general = config["GENERAL"]
    df, base_dir, from_zip = _resolve_source(dataset_cfg)

    n_total = len(df)
    n_excluded = int((df["split"] == "excluded").sum()) if "split" in df.columns else 0
    if "split" in df.columns:
        df = df[df["split"] != "excluded"].copy()

    # Resolver rutas absolutas al PNG16 y a su mascara binaria.
    if from_zip and "png" in df.columns and "mask" in df.columns:
        df["path"] = df["png"].map(lambda rel: str(base_dir / str(rel)))
        df["mask_path"] = df["mask"].map(lambda rel: str(base_dir / str(rel)))
    else:
        df["path"] = [str(base_dir / str(s) / f"{i}.png") for s, i in zip(df["study_id"], df["image_id"])]
        df["mask_path"] = [str(base_dir / str(s) / f"{i}_mask.png") for s, i in zip(df["study_id"], df["image_id"])]

    # En VinDr-Mammo la unidad de agrupacion es study_id; patient_id replica study_id para bootstrap y leakage.
    df["study_id"] = df["study_id"].astype(str)
    df["patient_id"] = df["study_id"]
    df["image_id"] = df["image_id"].astype(str)
    if "view_position" in df.columns and "view" not in df.columns:
        df["view"] = df["view_position"].astype(str)

    label_key = str(general.get("LABEL", DEFAULT_LABEL))
    if label_key not in LABEL_SCHEMES:
        raise ValueError(f"LABEL desconocido: {label_key!r}; opciones: {sorted(LABEL_SCHEMES)}")
    df = apply_label_scheme(df, LABEL_SCHEMES[label_key])

    require_files = bool(dataset_cfg.get("REQUIRE_FILES", True))
    if require_files:
        missing_png = int((~df["path"].map(os.path.exists)).sum())
        missing_mask = int((~df["mask_path"].map(os.path.exists)).sum())
        if missing_png or missing_mask:
            raise FileNotFoundError(
                f"Faltan archivos en disco ({base_dir}): {missing_png} PNG y {missing_mask} mascaras."
            )

    n_pos = int((df["cls"] == 1.0).sum())
    n_neg = int((df["cls"] == 0.0).sum())
    print(
        f"[dataset] cargado desde {base_dir}: {len(df)}/{n_total} imagenes "
        f"({n_excluded} copias +1 excluidas), LABEL={label_key} ({LABEL_SCHEMES[label_key]['title']}): "
        f"{n_pos} pos / {n_neg} neg ({100 * n_pos / max(len(df), 1):.1f} % pos)",
        flush=True,
    )
    return df


def _sample_studies_stratified(df: pd.DataFrame, *, fraction: float, seed: int) -> pd.DataFrame:
    """Submuestrea estudios completos (sin romper agrupacion ni dejar una sola clase) para pruebas rapidas."""
    study_tbl = df.groupby("study_id", as_index=False).agg(cls=("cls", "max"))
    rng = np.random.default_rng(seed)
    picked: list[str] = []
    for _, grp in study_tbl.groupby("cls"):
        k = max(2, min(len(grp), int(round(len(grp) * fraction))))
        picked.extend(rng.choice(grp["study_id"].to_numpy(), size=k, replace=False).tolist())
    return df[df["study_id"].isin(set(picked))].reset_index(drop=True)


def _undersample_train_negatives(df: pd.DataFrame, *, ratio: float, seed: int) -> pd.DataFrame:
    pos = df[df["cls"] >= 0.5]
    neg = df[df["cls"] < 0.5]
    n_neg = min(len(neg), int(round(len(pos) * ratio)))
    if len(pos) == 0 or n_neg <= 0:
        raise ValueError(f"undersample invalido: pos={len(pos)}, neg={len(neg)}, ratio={ratio}")
    out = pd.concat([pos, neg.sample(n=n_neg, random_state=seed)], ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def get_dataset_splits(config: dict[str, Any], ds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Devuelve ``(train, val, test)`` desde la columna ``split`` fija de TesisV5 (sin recalcular splits)."""
    if "split" not in ds.columns:
        raise KeyError("Falta la columna 'split' en el DataFrame del dataset.")
    general = config["GENERAL"]
    seed = int(general["RANDOM_SEED"])

    train = ds[ds["split"] == "training"].reset_index(drop=True)
    val = ds[ds["split"] == "validation"].reset_index(drop=True)
    test = ds[ds["split"] == "test"].reset_index(drop=True)

    if general.get("REDUCED_DATASET"):
        frac = float(general.get("REDUCED_FRACTION", 0.05))
        train = _sample_studies_stratified(train, fraction=frac, seed=seed)
        val = _sample_studies_stratified(val, fraction=frac, seed=seed + 1)
        test = _sample_studies_stratified(test, fraction=frac, seed=seed + 2)

    ratio = general.get("NO_FINDING_TO_FINDING_RATIO")
    if ratio is not None:
        train = _undersample_train_negatives(train, ratio=float(ratio), seed=seed)

    for name, frame in (("train", train), ("val", val), ("test", test)):
        n_pos = int((frame["cls"] >= 0.5).sum())
        n_neg = int(len(frame) - n_pos)
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"Split {name!r} necesita ambas clases (pos={n_pos}, neg={n_neg})")

    # Garantia dura de disyuncion por estudio.
    sets = {name: set(frame["study_id"].astype(str)) for name, frame in (("train", train), ("val", val), ("test", test))}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = sets[a] & sets[b]
        if overlap:
            raise ValueError(f"Leakage de study_id entre {a} y {b}: {len(overlap)} estudios")

    print(
        f"[splits] train={len(train)} ({train.study_id.nunique()} estudios)  "
        f"val={len(val)} ({val.study_id.nunique()} estudios)  "
        f"test={len(test)} ({test.study_id.nunique()} estudios)",
        flush=True,
    )
    return train, val, test
