"""Per-image pixel measurements of the VinDr-Mammo DICOMs and the parallel pass over all files."""

import hashlib
import json
import math
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

from . import convert, intensity, vindr

# Child processes are forked: no inherited OpenCV thread pool.
cv2.setNumThreads(0)

PROFILE_LEN = 256  # length of the resampled row/column profiles
THUMB_SIZE = 64  # side of the thumbnail kept for the PCA (~160 MB for 20,000 images)
PYRAMID_LEVELS = 6
PERCENTILES = (0.1, 1, 5, 25, 50, 75, 95, 99, 99.9)

_VALUES = np.arange(65536, dtype=np.float64)
_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)


def percentile_key(q: float) -> str:
    return f"p{str(q).replace('.', '_')}"


def normalize(raw: np.ndarray, ds) -> tuple[np.ndarray, np.ndarray]:
    """Bright is bright in uint16, not stretched; MONOCHROME1 is inverted against 2**BitsStored - 1. Also returns the declared padding, marked on the raw values."""
    pad = ds.get("PixelPaddingValue")
    if pad is None:
        padding = np.zeros(raw.shape, bool)
    else:
        lo, hi = sorted((int(pad), int(ds.get("PixelPaddingRangeLimit", pad))))
        padding = (raw >= lo) & (raw <= hi)
    slope = float(ds.get("RescaleSlope", 1))
    intercept = float(ds.get("RescaleIntercept", 0))
    arr = raw.astype(np.float64) * slope + intercept
    if ds.PhotometricInterpretation == "MONOCHROME1":
        arr = (2 ** int(ds.BitsStored) - 1) * slope + intercept - arr
    return np.rint(np.clip(arr, 0, 65535)).astype(np.uint16), padding


def load(study_id: str, image_id: str) -> tuple[np.ndarray, np.ndarray]:
    """One DICOM oriented as in `measure` (see `normalize`) and its declared padding."""
    ds = pydicom.dcmread(vindr.DICOM_DIR / study_id / f"{image_id}.dicom")
    return normalize(ds.pixel_array, ds)


def moments(h: np.ndarray, prefix: str) -> dict:
    """Exact moments, entropy and percentiles from a 65536-bin histogram."""
    n = int(h.sum())
    p = h / n
    mean = float(p @ _VALUES)
    d = _VALUES - mean
    d2 = d * d
    var = float(p @ d2)
    sd = var**0.5
    nz = np.flatnonzero(h)
    cdf = np.cumsum(h)
    out = {
        f"{prefix}_n": n,
        f"{prefix}_mean": mean,
        f"{prefix}_var": var,
        f"{prefix}_std": sd,
        f"{prefix}_skew": float(p @ (d2 * d)) / sd**3,
        f"{prefix}_kurtosis": float(p @ (d2 * d2)) / var**2 - 3,
        f"{prefix}_min": int(nz[0]),
        f"{prefix}_max": int(nz[-1]),
        f"{prefix}_levels": int(nz.size),
        f"{prefix}_entropy_bits": float(-(p[nz] * np.log2(p[nz])).sum()),
    }
    for q in PERCENTILES:
        out[f"{prefix}_{percentile_key(q)}"] = int(np.searchsorted(cdf, q / 100 * n))
    return out


def hist_percentile(h: np.ndarray, q: float) -> int:
    return int(np.searchsorted(np.cumsum(h), q / 100 * h.sum()))


def resample(x: np.ndarray, n: int = PROFILE_LEN) -> np.ndarray:
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def noise_and_sharpness(f: np.ndarray, valid: np.ndarray) -> dict:
    """Immerkær σ and Laplacian variance over the valid pixels (no padding nor its border)."""
    conv = np.abs(cv2.filter2D(f, -1, _IMMERKAER, borderType=cv2.BORDER_REFLECT))
    lap = cv2.Laplacian(f, cv2.CV_32F, ksize=3)
    return {"noise_sigma": float(np.sqrt(np.pi / 2) / 6 * conv[valid].mean()), "laplacian_var": float(lap[valid].var())}


def band_energy(f: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Std of each Laplacian pyramid band over the valid pixels; level 0 is the finest detail."""
    out = np.zeros(PYRAMID_LEVELS, np.float32)
    g, m = f, valid.astype(np.float32)
    for k in range(PYRAMID_LEVELS):
        down = cv2.pyrDown(g)
        band = g - cv2.pyrUp(down, dstsize=(g.shape[1], g.shape[0]))
        out[k] = band[m > 0.999].std()
        g = down
        m = cv2.resize(m, (down.shape[1], down.shape[0]), interpolation=cv2.INTER_AREA)
    return out


def canvas(img: np.ndarray, side: int) -> np.ndarray:
    """Long side to `side`, centered and not mirrored, zeros around."""
    h, w = img.shape
    s = side / max(h, w)
    nh, nw = round(h * s), round(w * s)
    out = np.zeros((side, side), np.float32)
    top, left = (side - nh) // 2, (side - nw) // 2
    out[top : top + nh, left : left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return out


def measure(path: Path) -> tuple[dict, dict, np.ndarray]:
    """One image: (scalars, small arrays, histogram of the image without padding)."""
    ds = pydicom.dcmread(path)
    raw = ds.pixel_array
    row = {
        "study_id": path.parent.name,
        "image_id": path.stem,
        "device": ds.get("ManufacturerModelName"),
        "pixel_hash": hashlib.blake2b(np.ascontiguousarray(raw).data, digest_size=16).hexdigest(),
        "pixeldata_bytes": len(ds.PixelData) if "PixelData" in ds else 0,
        "pixeldata_expected": int(ds.Rows) * int(ds.Columns) * int(ds.BitsAllocated) // 8 * int(ds.get("NumberOfFrames", 1) or 1),
        **vindr.header_fields(ds),
    }
    row["raw_min"], row["raw_max"] = int(raw.min()), int(raw.max())
    row["effective_bits"] = math.ceil(math.log2(row["raw_max"] - row["raw_min"] + 1))
    row["above_bits_stored"] = int((raw >= 2 ** int(ds.BitsStored)).sum())
    img, padding = normalize(raw, ds)
    stats, arrays, h_valid = measure_array(img, padding)
    return {**row, **stats}, arrays, h_valid


def measure_png(job: tuple[str, str, str], mode: str = "original") -> tuple[dict, dict, np.ndarray]:
    """One converted PNG of `convert`, `(study_id, image_id, device)`: the same measurements as `measure`, with the breast mask in place of the padding.
    `mode` (see `intensity.MODES`) picks the soft-clipped PNG or the per-image z-score instead, with the same mask."""
    study_id, image_id, device = job
    png, mask = intensity.load_as(study_id, image_id, mode)
    path = intensity.output_path(study_id, image_id) if mode == "softclip" else convert.output_paths(study_id, image_id)[0]
    row = {
        "study_id": study_id,
        "image_id": image_id,
        "device": device,
        "pixel_hash": hashlib.blake2b(np.ascontiguousarray(png).data, digest_size=16).hexdigest(),
        "png_bytes": path.stat().st_size,
        "png_min": int(png.min()),
        "png_max": int(png.max()),
    }
    row["effective_bits"] = math.ceil(math.log2(row["png_max"] - row["png_min"] + 1))
    stats, arrays, h_valid = measure_array(png, ~mask, offset=intensity.Z_CENTER if mode in intensity.Z_MODES else 0)
    return {**row, **stats}, arrays, h_valid


def measure_png_softclip(job: tuple[str, str, str]) -> tuple[dict, dict, np.ndarray]:
    return measure_png(job, "softclip")


def measure_png_zscore(job: tuple[str, str, str]) -> tuple[dict, dict, np.ndarray]:
    return measure_png(job, "zscore")


def measure_png_zscore_robust(job: tuple[str, str, str]) -> tuple[dict, dict, np.ndarray]:
    return measure_png(job, "zscore_robust")


PNG_MEASURES = {"original": measure_png, "softclip": measure_png_softclip, "zscore": measure_png_zscore, "zscore_robust": measure_png_zscore_robust}


def to_z(stats: pd.DataFrame, arrays: dict, center, scale) -> tuple[pd.DataFrame, dict]:
    """valid_* levels, profiles and thumbnails to (x - center) / scale; spreads, noise and bands to / scale, variances to / scale².
    `center` and `scale` are scalars or one value per row of `stats`; only the arrays present are converted."""
    c, s = (np.asarray(v, np.float64) for v in (center, scale))
    stats = stats.copy()
    levels = [col for col in stats if col.startswith("valid_") and col.removeprefix("valid_") in {"mean", "min", "max"} | {percentile_key(q) for q in PERCENTILES}]
    stats[levels] = (stats[levels].to_numpy(np.float64) - c.reshape(-1, 1)) / s.reshape(-1, 1)
    for col in ("valid_std", "noise_sigma"):
        stats[col] = stats[col] / s
    for col in ("valid_var", "laplacian_var"):
        stats[col] = stats[col] / s**2
    arrays = dict(arrays)
    for key, shift in (("row_profile", True), ("col_profile", True), ("thumb", True), ("bands", False)):
        if key in arrays:
            a = arrays[key].astype(np.float32)
            shape = (-1,) + (1,) * (a.ndim - 1)
            arrays[key] = ((a - c.reshape(shape)) if shift else a) / s.reshape(shape)
    return stats, arrays


def zscore_units(stats: pd.DataFrame, arrays: dict, mode: str = "zscore") -> tuple[pd.DataFrame, dict]:
    """Measurements of a z-score pass (`intensity.Z_MODES`) in std of each breast (robust std for "zscore_robust"); the background
    of profiles and thumbnails is 0, the center. full_*, border5_*, png_* and useful_bits include the background code 0 and stay in codes."""
    return to_z(stats, arrays, intensity.Z_CENTER, intensity.Z_SCALES[mode])


def own_center_scale(stats: pd.DataFrame, mode: str = "zscore") -> tuple[np.ndarray, np.ndarray]:
    """Center and scale of each image from its own valid_* moments, as `intensity.center_scale` (to put the DICOM in the units of a z-score pass).
    A zero scale (more than half of the pixels on one level, e.g. undeclared background) is NaN."""
    if mode == "zscore_robust":
        center, scale = stats.valid_p50.to_numpy(np.float64), (stats.valid_p75 - stats.valid_p25).to_numpy(np.float64) / intensity.IQR_TO_STD
    else:
        center, scale = stats.valid_mean.to_numpy(np.float64), stats.valid_std.to_numpy(np.float64)
    return center, np.where(scale > 0, scale, np.nan)


def measure_array(img: np.ndarray, padding: np.ndarray, offset: float = 0) -> tuple[dict, dict, np.ndarray]:
    """Pixel measurements of one oriented uint16 image outside `padding`: (scalars, small arrays, histogram without padding).
    `offset` is the level the padding takes in the bands and the thumbnail (the breast mean of a z-scored image, so its edge is not a step)."""
    row = {}
    not_padding = ~padding
    H, W = img.shape

    # Geometry: area without declared padding and the 5 px frame.
    row["padding_frac"] = float(padding.mean())
    cols, rows = np.flatnonzero(not_padding.any(0)), np.flatnonzero(not_padding.any(1))
    row.update(valid_x0=int(cols[0]), valid_x1=int(cols[-1]) + 1, valid_y0=int(rows[0]), valid_y1=int(rows[-1]) + 1)
    frame = np.concatenate([img[:5].ravel(), img[-5:].ravel(), img[5:-5, :5].ravel(), img[5:-5, -5:].ravel()])
    row.update(border5_mean=float(frame.mean()), border5_max=int(frame.max()), border5_zero_frac=float((frame == 0).mean()))

    # Intensity: exact histograms of the full image and without padding.
    h_full = np.bincount(img.ravel(), minlength=65536)
    h_valid = np.bincount(img[not_padding], minlength=65536)
    row.update(moments(h_full, "full"))
    row.update(moments(h_valid, "valid"))
    row["useful_bits"] = math.log2(row["valid_p99_9"] - row["valid_p0_1"] + 1)

    # Brightest pixel: where it falls and how many pixels share that value.
    my, mx = divmod(int(np.argmax(img)), W)
    row.update(max_x=mx, max_y=my, max_in_padding=bool(padding[my, mx]), max_value_frac=float(h_full[img.max()] / img.size))

    # Profiles and intensity centroid, without padding and not mirrored.
    f = img.astype(np.float32) * not_padding
    col_sums, row_sums = f.sum(0), f.sum(1)
    total = col_sums.sum()
    row["centroid_x"] = float(col_sums @ np.arange(W) / total / W)
    row["centroid_y"] = float(row_sums @ np.arange(H) / total / H)
    with np.errstate(invalid="ignore"):  # rows or columns that are all padding
        col_profile = col_sums / not_padding.sum(0)
        row_profile = row_sums / not_padding.sum(1)

    # Noise, sharpness and per-scale energy, away from the padding.
    valid = cv2.erode(not_padding.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    row.update(noise_and_sharpness(f, valid))
    g = (img.astype(np.float32) - offset) * not_padding if offset else f
    arrays = {
        "row_profile": resample(row_profile),
        "col_profile": resample(col_profile),
        "bands": band_energy(g, valid),
        "thumb": np.rint(canvas(g, THUMB_SIZE) + offset).astype(np.uint16),
    }
    return row, arrays, h_valid


def plus_one_copies(images: pd.DataFrame) -> pd.DataFrame:
    """Planmed images with raw maximum 10,001 and the image whose pixel matrix is exactly theirs minus 1
    (`original_*`, empty when there is none). The exact `pixel_hash` misses these copies."""
    by_hash = dict(zip(images.pixel_hash, images.image_id))
    shifted = images[(images.device == "Planmed Nuance") & (images.raw_max == 10001)]

    def original(r) -> str | None:
        raw = pydicom.dcmread(vindr.DICOM_DIR / r.study_id / f"{r.image_id}.dicom").pixel_array
        return by_hash.get(hashlib.blake2b(np.ascontiguousarray(raw - 1).data, digest_size=16).hexdigest())

    columns = ["image_id", "study_id", "split", "view_full", "breast_birads"]
    copies = shifted[columns].assign(original_image_id=[original(r) for r in shifted.itertuples()])
    return copies.merge(images[columns].add_prefix("original_"), on="original_image_id", how="left")


def save_copies(copies: pd.DataFrame, images: pd.DataFrame, path: Path = vindr.COPIES_CSV) -> str:
    """Writes `plus_one_copies` as the table `splits` reads: `copy`, `original` (empty when there is none), sorted by `copy`.
    An existing file must hold the same pairs, else it refuses; it is never rewritten."""
    table = copies.rename(columns={"image_id": "copy", "original_image_id": "original"})[["copy", "original"]].sort_values("copy", ignore_index=True)
    found = table.dropna(subset=["original"])
    known = set(images.image_id)
    if table["copy"].duplicated().any() or found.original.duplicated().any() or not set(found.original) | set(table["copy"]) <= known:
        raise convert.Incompatible("la tabla de copias repite imágenes o tiene identificadores que no están en el dataset")
    if path.exists():
        saved = pd.read_csv(path, dtype=str).sort_values("copy", ignore_index=True)
        if list(saved.columns) != ["copy", "original"] or not saved.fillna("").equals(table.fillna("").astype(str)):
            raise convert.Incompatible(f"{path} tiene otros pares que la detección actual; revisar antes de reemplazarlo")
        return "igual al guardado"
    table.to_csv(path, index=False)
    return "escrito"


def _init_worker() -> None:
    # One BLAS and one OpenCV thread per process: n_workers already splits the CPU.
    global _THREAD_LIMIT
    from threadpoolctl import threadpool_limits

    _THREAD_LIMIT = threadpool_limits(1)
    cv2.setNumThreads(0)


MEASURE_VERSION = 1  # bump when a measurement changes: caches of another version are refused
CACHE_FILES = ("images_stats.parquet", "arrays.npz", "device_hist.npz", "meta.json")


def _job_id(job) -> str:
    return job.stem if isinstance(job, Path) else job[1]


def cache_meta(mode: str | None = None) -> dict:
    """What a cache has to come from: the DICOMs (`mode=None`) or the PNG16 in one of `intensity.MODES`, with the parameters that change its values."""
    if mode is None:
        return {"measure_version": MEASURE_VERSION, "source": "dicom", "source_dir": str(vindr.DICOM_DIR)}
    meta = {"measure_version": MEASURE_VERSION, "source": "png16", "mode": mode, "convert_params_hash": convert.params_hash(convert.PARAMS), "source_dir": str(convert.OUT_DIR)}
    if mode == "softclip":
        meta.update(intensity_params_hash=intensity.params_hash(intensity.PARAMS), softclip_dir=str(intensity.OUT_DIR))
    if mode in intensity.Z_MODES:
        meta.update(z_center=intensity.Z_CENTER, z_scale=intensity.Z_SCALES[mode])
    return meta


def png_prefix(mode: str) -> str:
    """Cache prefix of a PNG pass: `png16_<mode>`, and for "softclip" also the version of `intensity`, so another version never reuses it."""
    return f"png16_softclip_v{intensity.VERSION}" if mode == "softclip" else f"png16_{mode}"


def cache_status(prefix: str) -> str:
    """"completo" when the four files of `compute` are there, "ausente" when none is; a partial cache (an interrupted pass) raises."""
    present = [(vindr.OUTPUT_DIR / f"{prefix}_{name}").exists() for name in CACHE_FILES]
    if all(present):
        return "completo"
    if not any(present):
        return "ausente"
    missing = [name for name, p in zip(CACHE_FILES, present) if not p]
    raise convert.Incompatible(f"caché {prefix} incompleta (faltan {', '.join(missing)}): borrar los archivos {prefix}_* de {vindr.OUTPUT_DIR} y volver a medir")


def load_cache(prefix: str, image_ids, meta: dict) -> tuple[pd.DataFrame, dict, dict]:
    """(stats sorted by `pos`, so row i is array row i; arrays; device histograms) of a complete cache, after checking that it comes from `meta`,
    holds exactly `image_ids` once each, that `pos` indexes every array row and that each device histogram adds up to its valid pixels."""
    cache_status(prefix)
    out = vindr.OUTPUT_DIR
    saved = json.loads((out / f"{prefix}_meta.json").read_text())
    differ = {k: (saved.get(k), v) for k, v in meta.items() if saved.get(k) != v}
    if differ:
        raise convert.Incompatible(f"caché {prefix} hecha con otra configuración {differ}: medir con otro prefijo o borrar sus archivos")
    stats = pd.read_parquet(out / f"{prefix}_images_stats.parquet").sort_values("pos", ignore_index=True)
    arrays = dict(np.load(out / f"{prefix}_arrays.npz"))
    h = np.load(out / f"{prefix}_device_hist.npz")
    device_hist = dict(zip(h["devices"], h["hist"]))
    n = len(stats)
    problems = []
    if stats.image_id.duplicated().any() or set(stats.image_id) != set(image_ids):
        problems.append("los identificadores no son exactamente los esperados")
    if sorted(stats.pos) != list(range(n)) or any(len(a) != n for a in arrays.values()):
        problems.append("pos no indexa las filas de los arrays")
    sums = stats.groupby("device").valid_n.sum()
    if set(device_hist) != set(sums.index) or any(int(device_hist[d].sum()) != int(sums[d]) for d in sums.index):
        problems.append("los histogramas por equipo no suman los píxeles válidos")
    if problems:
        raise convert.Incompatible(f"caché {prefix} inconsistente: {'; '.join(problems)}")
    return stats, arrays, device_hist


def compute(jobs: list, prefix: str, n_workers: int = 4, measure_fn=measure, meta: dict | None = None) -> None:
    """Writes `<prefix>_images_stats.parquet`, `<prefix>_arrays.npz` (aligned with `pos`) and `<prefix>_device_hist.npz` to `OUTPUT_DIR`, each
    through a temporary name, and last `<prefix>_meta.json` (`meta`, usually `cache_meta`, plus the image list), which marks the cache as complete.
    `jobs` are DICOM paths for `measure` or `(study_id, image_id, device)` for `measure_png`."""
    out_dir = vindr.OUTPUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    if cache_status(prefix) == "completo":
        raise FileExistsError(f"la caché {prefix} ya existe; usar otro prefijo")
    n = len(jobs)
    arrays = {k: np.zeros((n, PROFILE_LEN), np.float32) for k in ("row_profile", "col_profile")}
    arrays["bands"] = np.zeros((n, PYRAMID_LEVELS), np.float32)
    arrays["thumb"] = np.zeros((n, THUMB_SIZE, THUMB_SIZE), np.uint16)
    rows, device_hist = [], {}
    t0 = time.time()
    with mp.get_context("fork").Pool(n_workers, initializer=_init_worker, maxtasksperchild=200) as pool:
        for i, (row, arr, h_valid) in enumerate(pool.imap(measure_fn, jobs, chunksize=1)):
            rows.append({**row, "pos": i})
            for k in arrays:
                arrays[k][i] = arr[k]
            device_hist[row["device"]] = device_hist.get(row["device"], 0) + h_valid
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{n} imágenes  {(i + 1) / (time.time() - t0):.1f} img/s", flush=True)
    parts = {name: out_dir / f"{prefix}_{name.replace('.', '.part.')}" for name in CACHE_FILES[:3]}
    pd.DataFrame(rows).to_parquet(parts["images_stats.parquet"], index=False)
    np.savez(parts["arrays.npz"], **arrays)
    np.savez(parts["device_hist.npz"], devices=np.array(list(device_hist)), hist=np.stack(list(device_hist.values())))
    for name, part in parts.items():
        part.rename(out_dir / f"{prefix}_{name}")
    ids = sorted(_job_id(j) for j in jobs)
    (out_dir / f"{prefix}_meta.json").write_text(json.dumps({**(meta or {}), "n_images": n, "image_ids_sha1": hashlib.sha1("\n".join(ids).encode()).hexdigest()}, indent=2))
    print(f"listo: {n} imágenes en {(time.time() - t0) / 60:.1f} min")


def thumb_rows(stats: pd.DataFrame, arrays: dict, z: bool = False) -> np.ndarray:
    """64 px versions as PCA rows, in the order of `stats`: z clipped to ±5 (background 0) when `z`, otherwise divided by the p99.9 and clipped to 0 to 1.5."""
    t = arrays["thumb"][stats.pos.to_numpy()].astype(np.float32)
    t = np.clip(t, -5, 5) if z else np.clip(t / stats.valid_p99_9.to_numpy(np.float32)[:, None, None], 0, 1.5)
    return t.reshape(len(stats), -1)


def device_probe(stats: pd.DataFrame, rows: np.ndarray, split: pd.Series, n_components: int = 20, n_folds: int = 5, fit_on: str = "training", seed: int = 0) -> pd.DataFrame:
    """How well the global look identifies the device, without touching validation or test: out-of-fold over the `fit_on` images of `split`
    (final split by image_id), with folds by study stratified by device, and PCA and gradient boosting fitted on the other folds only.
    One row per image: device, prediction, fold and the most frequent device of the folds it was not in."""
    from sklearn.decomposition import PCA
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedGroupKFold

    idx = np.flatnonzero(split.reindex(stats.image_id).to_numpy() == fit_on)
    device, study = stats.device.to_numpy()[idx], stats.study_id.to_numpy()[idx]
    x = rows[idx]
    out = []
    for fold, (train, held) in enumerate(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(x, device, groups=study)):
        if set(study[train]) & set(study[held]):
            raise convert.Incompatible("un estudio quedó en dos pliegues")
        pca = PCA(n_components=n_components, random_state=0).fit(x[train])
        model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=42).fit(pca.transform(x[train]), device[train])
        predicted = model.predict(pca.transform(x[held]))
        out.append(pd.DataFrame({"image_id": stats.image_id.to_numpy()[idx][held], "device": device[held], "predicted": predicted, "hit": predicted == device[held], "fold": fold, "majority": pd.Series(device[train]).mode().iloc[0]}))
    return pd.concat(out, ignore_index=True)
