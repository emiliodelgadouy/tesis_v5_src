"""Intensity normalization with soft clipping: PNG16 of `convert` -> PNG16 on a scale common to every device.

L and U are P_LO and P_HI of the TRAIN breast pixels of each device (TRAIN is the final training of `splits`) and are fitted once; the same transformation
is applied to every split and at inference. Geometry, masks and boxes are those of `convert`; its PNG16 are only read."""

import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import convert, splits, vindr

cv2.setNumThreads(0)

# Version 1 (png16_1536_softclip) was fitted on the official training minus only the +1 pairs that crossed the official split.
# Version 2 (png16_1536_softclip_v2) was fitted on the official training without the +1 copy studies (15.960 images), before
# validation was carved from training; both stay on disk unused. Version 3 fits on the final training of `splits` (train_val20).
OUT_DIR = vindr.DATA_DIR / "png16_1536_softclip_v3"
VERSION = 3
PARAMS = {
    "p_lo": 0.1,  # percentile of the TRAIN breast pixels of each device -> L
    "p_hi": 99.9,  # -> U
    "margin": 0.05,  # share of [0, 1] kept below L and above U for the soft tails; [L, U] maps linearly to [margin, 1 - margin]
    "domain": [1, 65535],  # tissue values the tails still map inside [0, 1] (the PNG16 tissue is >= 1)
    "train": "splits.training_images",  # final training split (official training without the +1 copy studies and without validation)
}
CODE_SPAN = 65534  # tissue code = 1 + round(CODE_SPAN * y), so tissue is 1..65535 and the background stays 0

MODES = ("original", "softclip", "zscore", "zscore_robust")  # the PNG16 of `convert`, the soft-clipped PNG16 of `build`, the per-image z-scores of `zscore`
Z_MODES = ("zscore", "zscore_robust")
Z_CENTER = 32768  # code of the breast center (mean or median) in `zscore`
Z_SCALES = {
    "zscore": 2048,  # codes per std: ±16 std fit in 1..65535 (the breast never goes past 14.2) with a finer step than any device (std at most 1,460 levels)
    "zscore_robust": 512,  # codes per robust std: ±64 fit (the breast goes from -55.1 to 33.5); the step is at most 3.5 levels of the PNG16 (robust std at most 1,779), far below the noise
}
IQR_TO_STD = 1.349  # IQR of a standard normal: IQR / 1.349 is the std when the tissue is Gaussian


def params_hash(params: dict) -> str:
    return hashlib.sha1(json.dumps({"version": VERSION, **params}, sort_keys=True).encode()).hexdigest()[:12]


def tail_scale(D: float, margin: float, k: float) -> float | None:
    """asinh scale s with s * asinh(D / s) = margin / k: the tail leaves [L, U] with the slope of the linear part and reaches
    the margin exactly at the domain end. None when the linear continuation already fits in the margin (no compression needed)."""
    target = margin / k
    if D <= 0 or target >= D:
        return None
    lo, hi = 1e-9 * D, 1e9 * D  # s * asinh(D / s) grows from 0 to D
    for _ in range(200):
        s = (lo * hi) ** 0.5
        lo, hi = (s, hi) if s * np.arcsinh(D / s) < target else (lo, s)
    return float((lo * hi) ** 0.5)


def make_bounds(L: float, U: float, params: dict = PARAMS) -> dict:
    """Every number the transformation of one device needs."""
    if not U > L:
        raise convert.Incompatible(f"U ({U}) must be greater than L ({L})")
    m, (d0, d1) = params["margin"], params["domain"]
    k = (1 - 2 * m) / (U - L)
    return {"L": float(L), "U": float(U), "k": k, "D_lo": float(L - d0), "D_hi": float(d1 - U), "s_lo": tail_scale(L - d0, m, k), "s_hi": tail_scale(d1 - U, m, k)}


def _tail(d: np.ndarray, D: float, s: float | None, margin: float, k: float) -> np.ndarray:
    return k * d if s is None else margin * np.arcsinh(d / s) / np.arcsinh(D / s)


def soft_clip(values: np.ndarray, b: dict, margin: float = PARAMS["margin"]) -> np.ndarray:
    """y in [0, 1]: linear m + k (I - L) on [L, U]; below L and above U, asinh tails that are continuous with the same slope at L and U,
    monotone, and end at 0 and 1 on the domain limits."""
    v = np.asarray(values, np.float64)
    y = margin + b["k"] * (v - b["L"])
    lo, hi = v < b["L"], v > b["U"]
    y[lo] = margin - _tail(b["L"] - v[lo], b["D_lo"], b["s_lo"], margin, b["k"])
    y[hi] = 1 - margin + _tail(v[hi] - b["U"], b["D_hi"], b["s_hi"], margin, b["k"])
    return y


def inverse(y: np.ndarray, b: dict, margin: float = PARAMS["margin"]) -> np.ndarray:
    """Intensity of the PNG16 for each y of `soft_clip`."""
    y = np.asarray(y, np.float64)
    v = b["L"] + (y - margin) / b["k"]

    def untail(t, D, s):
        return t / b["k"] if s is None else s * np.sinh(t / margin * np.arcsinh(D / s))

    lo, hi = y < margin, y > 1 - margin
    v[lo] = b["L"] - untail(margin - y[lo], b["D_lo"], b["s_lo"])
    v[hi] = b["U"] + untail(y[hi] - (1 - margin), b["D_hi"], b["s_hi"])
    return v


def encode(y: np.ndarray) -> np.ndarray:
    return (1 + np.rint(y * CODE_SPAN)).astype(np.uint16)


def decode(code: np.ndarray) -> np.ndarray:
    """y of each tissue code (1..65535); the background code 0 has no y."""
    return (code.astype(np.float64) - 1) / CODE_SPAN


def transform(png: np.ndarray, mask: np.ndarray, b: dict, params: dict = PARAMS) -> np.ndarray:
    """Normalized uint16 image: 0 outside the mask, 1 + round(65534 * y) on it. No 8-bit step and nothing outside the mask changes."""
    tissue = png[mask]
    d0, d1 = params["domain"]
    if tissue.size and (tissue.min() < d0 or tissue.max() > d1):
        raise convert.Incompatible(f"tissue outside the domain {d0}–{d1}")
    out = np.zeros(png.shape, np.uint16)
    out[mask] = encode(soft_clip(tissue, b, params["margin"]))
    return out


def train_images(base: pd.DataFrame) -> list[str]:
    """TRAIN image ids for the bounds: the final training of `splits` (official training without the +1 copy studies and without validation)."""
    return splits.training_images(base)


def _ids_sha1(ids: list[str]) -> str:
    return hashlib.sha1("\n".join(ids).encode()).hexdigest()


def provenance_problems(norm: dict, manifest: pd.DataFrame, base: pd.DataFrame, params: dict = PARAMS) -> list[str]:
    """What in a saved `normalization.json` does not match the current parameters, TRAIN images and source PNG16; empty when it matches."""
    ids = train_images(base)
    problems = []
    if norm.get("params_hash") != params_hash(params):
        problems.append(f"params_hash {norm.get('params_hash')} distinto del actual {params_hash(params)}")
    if norm.get("train", {}).get("image_ids_sha1") != _ids_sha1(ids):
        problems.append(f"TRAIN de {norm.get('train', {}).get('n_images')} imágenes distinto del actual ({len(ids)})")
    if norm.get("source_params_hash") != sorted(manifest.params_hash.unique()) or norm.get("source_dir") != str(convert.OUT_DIR):
        problems.append("PNG16 de origen distintos (source_dir o source_params_hash)")
    return problems


_JOB: dict = {}


def _init_worker() -> None:
    global _THREAD_LIMIT
    from threadpoolctl import threadpool_limits

    _THREAD_LIMIT = threadpool_limits(1)
    cv2.setNumThreads(0)


def _chunks(jobs: list, size: int = 40) -> list[list]:
    return [jobs[i : i + size] for i in range(0, len(jobs), size)]


def _tissue_hist(chunk: list[tuple]) -> dict:
    out = {}
    for study_id, image_id, device in chunk:
        png, mask = convert.load_png(study_id, image_id)
        out[device] = out.get(device, 0) + np.bincount(png[mask], minlength=65536)
    return out


def fit(manifest: pd.DataFrame, image_ids: list[str], params: dict = PARAMS, n_workers: int = 12) -> dict:
    """Bounds of each device from the 65,536-bin histogram of the breast pixels of `image_ids` (TRAIN only)."""
    rows = manifest[manifest.image_id.isin(set(image_ids))]
    jobs = list(zip(rows.study_id, rows.image_id, rows.device))
    hists = {}
    with mp.get_context("fork").Pool(n_workers, initializer=_init_worker, maxtasksperchild=200) as pool:
        for part in pool.imap_unordered(_tissue_hist, _chunks(jobs)):
            for device, h in part.items():
                hists[device] = hists.get(device, 0) + h
    bounds = {}
    for device, h in sorted(hists.items()):
        cdf, n = np.cumsum(h), int(h.sum())
        L, U = (int(np.searchsorted(cdf, q / 100 * n)) for q in (params["p_lo"], params["p_hi"]))
        bounds[device] = {**make_bounds(L, U, params), "n_images": int((rows.device == device).sum()), "n_pixels": n}
    return bounds


def describe(params: dict = PARAMS) -> str:
    m = params["margin"]
    return (
        f"y = {m} + k (I - L) on [L, U], k = {1 - 2 * m:g} / (U - L); "
        f"y = {m} - {m} asinh((L - I) / s_lo) / asinh(D_lo / s_lo) below L and y = {1 - m:g} + {m} asinh((I - U) / s_hi) / asinh(D_hi / s_hi) above U, "
        "D_lo = L - domain[0], D_hi = domain[1] - U, s chosen so the slope at L and U equals k (linear tail when s is null); "
        f"png = 1 + round({CODE_SPAN} y) on the breast mask of convert, 0 elsewhere"
    )


def load_normalization(out_dir: Path = OUT_DIR) -> dict:
    return json.loads((out_dir / "normalization.json").read_text())


def output_path(study_id: str, image_id: str, out_dir: Path = OUT_DIR) -> Path:
    return out_dir / study_id / f"{image_id}.png"


def load(study_id: str, image_id: str, normalized: bool = True, out_dir: Path = OUT_DIR) -> tuple[np.ndarray, np.ndarray]:
    """(uint16 image, breast mask). `normalized=False` gives the original PNG16 of `convert`, to compare against the pipeline without normalization."""
    png, mask = convert.load_png(study_id, image_id)
    if normalized:
        png = cv2.imread(str(output_path(study_id, image_id, out_dir)), cv2.IMREAD_UNCHANGED)
    return png, mask


def center_scale(tissue: np.ndarray, mode: str = "zscore") -> tuple[float, float]:
    """Center and scale of the breast pixels: mean and std for "zscore"; median and IQR / IQR_TO_STD for "zscore_robust",
    which ignore the dark skin tail (percentiles as the smallest level reaching the fraction, like `pixels.moments`)."""
    tissue = np.asarray(tissue, np.float64)
    if mode == "zscore_robust":
        p25, p50, p75 = np.percentile(tissue, [25, 50, 75], method="inverted_cdf")
        return float(p50), float(p75 - p25) / IQR_TO_STD
    return float(tissue.mean()), float(tissue.std())


def zscore(png: np.ndarray, mask: np.ndarray, mode: str = "zscore") -> np.ndarray:
    """Per-image z-score with the center and scale of the breast pixels only (`center_scale`): Z_CENTER + round(Z_SCALES[mode] z) clipped to 1..65535 on the mask, 0 elsewhere."""
    tissue = png[mask].astype(np.float64)
    center, scale = center_scale(tissue, mode)
    out = np.zeros(png.shape, np.uint16)
    out[mask] = np.clip(np.rint(Z_CENTER + Z_SCALES[mode] * (tissue - center) / scale), 1, 65535).astype(np.uint16)
    return out


def zscore_decode(code: np.ndarray, mode: str = "zscore") -> np.ndarray:
    """z of each tissue code of `zscore`."""
    return (np.asarray(code, np.float64) - Z_CENTER) / Z_SCALES[mode]


def load_as(study_id: str, image_id: str, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """(uint16 image, breast mask) of one PNG in one of MODES; the z-scores are computed on the fly from the PNG16 of `convert`."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    png, mask = load(study_id, image_id, normalized=mode == "softclip")
    return (zscore(png, mask, mode), mask) if mode in Z_MODES else (png, mask)


def apply(png: np.ndarray, mask: np.ndarray, device: str, norm: dict) -> np.ndarray:
    """Inference: the saved transformation of `device`, without recomputing any percentile."""
    if device not in norm["bounds"]:
        raise convert.Incompatible(f"no bounds for device {device!r}")
    return transform(png, mask, norm["bounds"][device], norm["params"])


def _normalize_one(job: tuple) -> tuple[dict, np.ndarray, np.ndarray]:
    study_id, image_id, device, split = job
    norm, out_dir = _JOB["norm"], _JOB["out_dir"]
    b = norm["bounds"][device]
    png, mask = convert.load_png(study_id, image_id)
    out = apply(png, mask, device, norm)
    status = convert.write_png(output_path(study_id, image_id, out_dir), out)
    tissue, code = png[mask], out[mask]
    y = decode(code)
    row = {
        "study_id": study_id, "image_id": image_id, "device": device, "split": split, "status": status,
        "L": b["L"], "U": b["U"], "n_tissue": int(tissue.size),
        "below_L": int((tissue < b["L"]).sum()), "above_U": int((tissue > b["U"]).sum()),
        "in_min": int(tissue.min()), "in_max": int(tissue.max()), "in_mean": float(tissue.mean()), "in_std": float(tissue.std()),
        "out_min": int(code.min()), "out_max": int(code.max()), "y_min": float(y.min()), "y_max": float(y.max()), "y_mean": float(y.mean()), "y_std": float(y.std()),
        "tissue_out_0": int((code == 0).sum()), "tissue_out_65535": int((code == 65535).sum()),
        "background_nonzero": int((out[~mask] != 0).sum()), "out_dtype": str(out.dtype), "out_shape": f"{out.shape[0]}x{out.shape[1]}",
        "monotone_ok": bool(np.all(np.diff(code[np.argsort(tissue, kind="stable")].astype(np.int64)) >= 0)),
    }
    return row, np.bincount(tissue, minlength=65536), np.bincount(code, minlength=65536)


def _normalize_chunk(chunk: list[tuple]) -> tuple[list, list, dict]:
    rows, errors, hists = [], [], {}
    for job in chunk:
        try:
            row, h_in, h_out = _normalize_one(job)
        except Exception as exc:
            errors.append({"study_id": job[0], "image_id": job[1], "error": f"{type(exc).__name__}: {exc}"})
            continue
        rows.append(row)
        key = (row["device"], row["split"])
        prev = hists.get(key, (0, 0))
        hists[key] = (prev[0] + h_in, prev[1] + h_out)
    return rows, errors, hists


def build(manifest: pd.DataFrame, base: pd.DataFrame, out_dir: Path = OUT_DIR, params: dict = PARAMS, n_workers: int = 12) -> None:
    """Fits the bounds on TRAIN (once, saved in `normalization.json`) and writes every normalized PNG16 (resumable, never overwrites),
    plus `hist.npz` (before/after histograms by device and split), `errors.jsonl` and, last, `stats.parquet`, which marks the build as complete.
    A saved `normalization.json` with other parameters, TRAIN images or source PNG16 is refused."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "normalization.json"
    if path.exists():
        norm = json.loads(path.read_text())
        if problems := provenance_problems(norm, manifest, base, params):
            raise convert.Incompatible(f"{path} no corresponde a la configuración actual ({'; '.join(problems)}); subir VERSION y usar otra carpeta")
    else:
        t0 = time.time()
        ids = train_images(base)
        official = set(base.image_id[base.split == "training"])
        norm = {
            "version": VERSION, "params": params, "params_hash": params_hash(params), "function": describe(params),
            "source_dir": str(convert.OUT_DIR), "source_params_hash": sorted(manifest.params_hash.unique()),
            "train": {"policy": params["train"], "n_images": len(ids), "image_ids_sha1": _ids_sha1(ids), "excluded_from_official_training": sorted(official - set(ids))},
            "bounds": fit(manifest, ids, params, n_workers),
        }
        path.write_text(json.dumps(norm, indent=2))
        print(f"cotas: {len(ids)} imágenes de TRAIN en {(time.time() - t0) / 60:.1f} min")
    split = base.set_index("image_id").split
    jobs = [(s, i, d, split[i]) for s, i, d in zip(manifest.study_id, manifest.image_id, manifest.device)]
    _JOB.update(norm=norm, out_dir=out_dir)
    rows, errors, hists = [], [], {}
    t0, next_report = time.time(), 2000
    with mp.get_context("fork").Pool(n_workers, initializer=_init_worker, maxtasksperchild=50) as pool:
        for part_rows, part_errors, part_hists in pool.imap_unordered(_normalize_chunk, _chunks(jobs)):
            rows += part_rows
            errors += part_errors
            for key, (h_in, h_out) in part_hists.items():
                prev = hists.get(key, (0, 0))
                hists[key] = (prev[0] + h_in, prev[1] + h_out)
            if len(rows) >= next_report:
                print(f"{len(rows)}/{len(jobs)} imágenes  {len(rows) / (time.time() - t0):.1f} img/s", flush=True)
                next_report += 2000
    keys = sorted(hists)
    np.savez(out_dir / "hist.npz", device=np.array([k[0] for k in keys]), split=np.array([k[1] for k in keys]), before=np.stack([hists[k][0] for k in keys]), after=np.stack([hists[k][1] for k in keys]))
    with (out_dir / "errors.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(e) + "\n" for e in errors)
    part = out_dir / "stats.part.parquet"
    pd.DataFrame(rows).sort_values(["study_id", "image_id"], ignore_index=True).to_parquet(part, index=False)
    part.rename(out_dir / "stats.parquet")
    print(f"listo: {len(rows)} imágenes, {len(errors)} errores en {(time.time() - t0) / 60:.1f} min")


def check(manifest: pd.DataFrame, base: pd.DataFrame, out_dir: Path = OUT_DIR, params: dict = PARAMS) -> pd.Series:
    """The soft-clipped dataset is complete and comes from the current parameters, TRAIN and source PNG16; raises with what to do otherwise."""
    if not (out_dir / "normalization.json").exists():
        raise convert.Incompatible(f"no existe {out_dir / 'normalization.json'}: construir el dataset con intensity.build(manifest, base) (escribe 20.000 PNG en {out_dir})")
    if not (out_dir / "stats.parquet").exists():
        raise convert.Incompatible(f"{out_dir} está incompleto (falta stats.parquet): volver a correr intensity.build, que retoma sin pisar")
    norm, stats, _, errors = load_outputs(out_dir)
    if problems := provenance_problems(norm, manifest, base, params):
        raise convert.Incompatible(f"{out_dir} no corresponde a la configuración actual ({'; '.join(problems)}); subir VERSION y usar otra carpeta")
    result = pd.Series({
        "imágenes del manifest sin PNG normalizado": len(set(manifest.image_id) - set(stats.image_id)),
        "imágenes normalizadas que no están en el manifest": len(set(stats.image_id) - set(manifest.image_id)),
        "errores": len(errors),
        "fondo distinto de 0 (píxeles)": int(stats.background_nonzero.sum()),
        "tejido en 0 (píxeles)": int(stats.tissue_out_0.sum()),
        "imágenes con orden no monótono": int((~stats.monotone_ok).sum()),
    }, name="n").rename_axis("chequeo")
    if result.any():
        raise convert.Incompatible(f"{out_dir} no pasa la verificación: {result[result > 0].to_dict()}")
    return pd.concat([result, pd.Series({"versión": norm["version"], "imágenes de TRAIN": norm["train"]["n_images"]}, name="n")])


def summarize(h: np.ndarray, values: np.ndarray) -> dict:
    """n, mean, std, min, max and percentiles of the pixels counted in histogram `h`, whose bins hold `values`."""
    n = h.sum()
    p = h / n
    mean = float(p @ values)
    nz, cdf = np.flatnonzero(h), np.cumsum(h)
    out = {"n_px": int(n), "media": mean, "desvío": float(np.sqrt(p @ (values - mean) ** 2)), "mín": float(values[nz[0]]), "máx": float(values[nz[-1]])}
    for q in (0.1, 1, 50, 99, 99.9):
        out[f"P{q:g}".replace(".", ",")] = float(values[np.searchsorted(cdf, q / 100 * n)])
    return out


def load_outputs(out_dir: Path = OUT_DIR) -> tuple[dict, pd.DataFrame, dict, pd.DataFrame]:
    """`normalization.json`, `stats.parquet`, the histograms of `hist.npz` as {(device, split): (before, after)} and `errors.jsonl`."""
    h = np.load(out_dir / "hist.npz")
    hists = {(d, s): (b, a) for d, s, b, a in zip(h["device"], h["split"], h["before"], h["after"])}
    errors = out_dir / "errors.jsonl"
    errors = pd.read_json(errors, lines=True) if errors.stat().st_size else pd.DataFrame(columns=["study_id", "image_id", "error"])
    return load_normalization(out_dir), pd.read_parquet(out_dir / "stats.parquet"), hists, errors
