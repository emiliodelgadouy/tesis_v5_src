"""VinDr-Mammo DICOM -> 16-bit PNG on a square canvas: breast mask, chest wall on the left, native intensity units."""

import hashlib
import json
import multiprocessing as mp
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pydicom

from . import vindr

cv2.setNumThreads(0)

OUT_DIR = vindr.DATA_DIR / "png16_1536"
VERSION = 1
PARAMS = {
    "side": 1536,  # canvas side
    "margin": 16,  # original pixels kept around the breast bounding box
    "open_kernel": 5,  # opening that detaches labels and specks before picking the breast
    "uniform_frac": 0.5,  # a component whose mode covers this share is a burned-in strip or label, not tissue
    "second_component_review": 0.25,  # another tissue-like component this large (vs the breast) flags the image for review
    "tissue_min": {},  # optional oriented threshold per device; empty = every non-padding pixel is a candidate
}
BOX_COLUMNS = ["xmin", "ymin", "xmax", "ymax"]


class Incompatible(Exception):
    pass


def params_hash(params: dict) -> str:
    return hashlib.sha1(json.dumps({"version": VERSION, **params}, sort_keys=True).encode()).hexdigest()[:12]


def read(path: Path) -> tuple[np.ndarray, dict]:
    """Raw stored values and the header fields the conversion needs. The DICOM is only read."""
    ds = pydicom.dcmread(path)
    raw = ds.pixel_array
    if raw.ndim != 2:
        raise Incompatible(f"shape {raw.shape}")
    pad, limit = ds.get("PixelPaddingValue"), ds.get("PixelPaddingRangeLimit")
    spacing = ds.get("ImagerPixelSpacing") or ds.get("PixelSpacing")
    hdr = {
        "study_id": path.parent.name,
        "image_id": path.stem,
        "device": ds.get("ManufacturerModelName"),
        "photometric": str(ds.PhotometricInterpretation),
        "bits_stored": int(ds.BitsStored),
        "pixel_padding_value": None if pad is None else int(pad),
        "pixel_padding_range_limit": None if limit is None else int(limit),
        "image_laterality": str(ds.get("ImageLaterality", "") or "").upper() or None,
        "view_position": str(ds.get("ViewPosition", "") or "") or None,
        "rows": int(raw.shape[0]),
        "columns": int(raw.shape[1]),
        "spacing_mm": None if not spacing else float(spacing[1]),
    }
    if hdr["photometric"] not in ("MONOCHROME1", "MONOCHROME2"):
        raise Incompatible(f"photometric {hdr['photometric']}")
    return raw, hdr


def padding_mask(raw: np.ndarray, hdr: dict) -> tuple[np.ndarray, str]:
    """Declared background on the raw values: GIOTTO range, Planmed `raw >= pad` (its background is 10,000 or 10,001), otherwise `raw == pad`."""
    pad, limit = hdr["pixel_padding_value"], hdr["pixel_padding_range_limit"]
    if pad is None:
        return np.zeros(raw.shape, bool), "none"
    if limit is not None:
        lo, hi = sorted((pad, limit))
        return (raw >= lo) & (raw <= hi), "range"
    if hdr["photometric"] == "MONOCHROME1":
        return raw >= pad, "at_or_above_value"
    return raw == pad, "value"


def orient(raw: np.ndarray, valid: np.ndarray, hdr: dict) -> tuple[np.ndarray, dict]:
    """Dense tissue = high, in the device's own units. MONOCHROME2 keeps the raw value; MONOCHROME1 is
    inverted against the padding value when every valid pixel is below it (Planmed: 10000 - raw), else against 2**BitsStored - 1."""
    values = raw.astype(np.int64)
    valid_max = int(values[valid].max()) if valid.any() else None
    info = {"valid_raw_min": int(values[valid].min()) if valid.any() else None, "valid_raw_max": valid_max}
    if hdr["photometric"] == "MONOCHROME2":
        return values, {**info, "invert_reference": None, "intensity": "png = raw"}
    pad = hdr["pixel_padding_value"]
    ref = pad if pad is not None and valid_max is not None and valid_max < pad else 2 ** hdr["bits_stored"] - 1
    oriented = ref - values
    if valid.any() and int(oriented[valid].min()) < 0:
        raise Incompatible(f"MONOCHROME1 inverted against {ref} leaves negative valid pixels")
    return oriented, {**info, "invert_reference": int(ref), "intensity": f"png = {ref} - raw"}


def fill_holes(mask: np.ndarray) -> np.ndarray:
    m = np.pad(mask.astype(np.uint8), 1)
    cv2.floodFill(m, None, (0, 0), 2)
    return (m != 2)[1:-1, 1:-1]


def breast_mask(img: np.ndarray, valid: np.ndarray, hdr: dict, params: dict) -> tuple[np.ndarray, dict]:
    """Largest non-uniform connected component of the valid pixels, rebuilt to its edge and with its holes filled.

    The opening detaches the Siemens label and specks; components where one value covers `uniform_frac`
    (the raw-0 strip in three Planmed images, burned-in labels) are skipped even when they are the largest.
    """
    candidate = valid.copy()
    threshold = params["tissue_min"].get(hdr["device"])
    if threshold is not None:
        candidate &= img >= threshold
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (params["open_kernel"], params["open_kernel"]))
    opened = cv2.morphologyEx(candidate.astype(np.uint8), cv2.MORPH_OPEN, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    kept, skipped_uniform = [], 0
    for k in np.argsort(-areas[1:]) + 1:
        values = img[labels == k]
        if np.bincount(values - values.min()).max() / values.size >= params["uniform_frac"]:
            skipped_uniform += not kept  # only uniform components larger than the breast matter for review
            continue
        kept.append(k)
        if len(kept) == 2:
            break
    if not kept:
        raise Incompatible("no non-uniform component")
    component = labels == kept[0]
    mask = fill_holes(candidate & cv2.dilate(component.astype(np.uint8), kernel).astype(bool))
    second = float(areas[kept[1]] / areas[kept[0]]) if len(kept) == 2 else 0.0
    return mask, {
        "n_components": int(n - 1),
        "skipped_uniform": skipped_uniform,
        "second_component_ratio": second,
        "mask_review": bool(skipped_uniform > 0 or second > params["second_component_review"]),
        "mask_frac": float(mask.mean()),
        "valid_outside_mask_frac": float((valid & ~mask).sum() / max(valid.sum(), 1)),
    }


def chest_wall_side(mask: np.ndarray, laterality: str | None) -> tuple[str, str | None, bool]:
    """Side whose border band the mask touches in more rows; the tag decides when it is not conclusive.
    Returns (side used, side detected or None, review flag: detected disagrees with the tag)."""
    band = max(1, mask.shape[1] // 50)
    left, right = mask[:, :band].any(1).mean(), mask[:, -band:].any(1).mean()
    detected = None if abs(left - right) < 0.05 else ("left" if left > right else "right")
    tag = {"L": "left", "R": "right"}.get(laterality or "")
    side = detected or tag or "left"
    return side, detected, detected is None or (tag is not None and detected != tag)


def crop_box(mask: np.ndarray, margin: int) -> tuple[int, int, int, int]:
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    h, w = mask.shape
    return max(0, cols[0] - margin), max(0, rows[0] - margin), min(w, cols[-1] + 1 + margin), min(h, rows[-1] + 1 + margin)


def resize_masked(img: np.ndarray, mask: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray, float]:
    """One scale for both axes, never enlarging. Area average over tissue only, so the skin edge does not darken."""
    h, w = img.shape
    s = min(1.0, side / max(h, w))
    if s == 1.0:
        out = np.where(mask, np.maximum(img, 1), 0)
        return out.astype(np.uint16), mask, s
    size = (min(side, max(1, round(w * s))), min(side, max(1, round(h * s))))
    m = mask.astype(np.float32)
    num = cv2.resize(img.astype(np.float32) * m, size, interpolation=cv2.INTER_AREA)
    den = cv2.resize(m, size, interpolation=cv2.INTER_AREA)
    mask_r = den >= 0.5
    with np.errstate(invalid="ignore", divide="ignore"):
        values = np.rint(num / den)
    out = np.where(mask_r, np.clip(values, 1, 65535), 0)
    return out.astype(np.uint16), mask_r, s


def transform_box(x0: float, y0: float, x1: float, y1: float, meta: dict) -> tuple[float, float, float, float]:
    """Mirror, crop, scale and canvas offset, in that order."""
    if meta["flipped"]:
        x0, x1 = meta["columns"] - x1, meta["columns"] - x0
    x0, x1 = x0 - meta["crop_x0"], x1 - meta["crop_x0"]
    y0, y1 = y0 - meta["crop_y0"], y1 - meta["crop_y0"]
    return (
        x0 * meta["scale_x"] + meta["pad_left"],
        y0 * meta["scale_y"] + meta["pad_top"],
        x1 * meta["scale_x"] + meta["pad_left"],
        y1 * meta["scale_y"] + meta["pad_top"],
    )


def inverse_box(x0: float, y0: float, x1: float, y1: float, meta: dict) -> tuple[float, float, float, float]:
    """Canvas coordinates back to the original DICOM pixels."""
    x0, x1 = (x0 - meta["pad_left"]) / meta["scale_x"] + meta["crop_x0"], (x1 - meta["pad_left"]) / meta["scale_x"] + meta["crop_x0"]
    y0, y1 = (y0 - meta["pad_top"]) / meta["scale_y"] + meta["crop_y0"], (y1 - meta["pad_top"]) / meta["scale_y"] + meta["crop_y0"]
    if meta["flipped"]:
        x0, x1 = meta["columns"] - x1, meta["columns"] - x0
    return x0, y0, x1, y1


def box_rows(boxes: list[dict], meta: dict, mask: np.ndarray) -> list[dict]:
    """Each original box in canvas coordinates, whether it had to be clipped and the share of it inside the breast mask."""
    side = mask.shape[0]
    out = []
    for b in boxes:
        x0, y0, x1, y1 = transform_box(*(b[c] for c in BOX_COLUMNS), meta)
        clipped = min(x0, y0) < 0 or max(x1, y1) > side
        x0, y0, x1, y1 = (float(np.clip(v, 0, side)) for v in (x0, y0, x1, y1))
        region = mask[int(np.floor(y0)) : int(np.ceil(y1)), int(np.floor(x0)) : int(np.ceil(x1))]
        out.append({"finding_row": b["finding_row"], "x0": x0, "y0": y0, "x1": x1, "y1": y1, "clipped": bool(clipped), "box_in_mask_frac": float(region.mean()) if region.size else None})
    return out


def process(path: Path, boxes: list[dict] = (), params: dict = PARAMS, keep: bool = False) -> dict:
    """Converts one DICOM in memory: {"canvas", "canvas_mask", "meta"} plus the intermediate arrays when `keep`."""
    raw, hdr = read(path)
    padding, padding_rule = padding_mask(raw, hdr)
    valid = ~padding
    img, intensity = orient(raw, valid, hdr)
    mask, mask_info = breast_mask(img, valid, hdr, params)
    valid_img = np.where(valid, img, -1)
    my, mx = np.unravel_index(int(np.argmax(valid_img)), img.shape)
    tissue = img[mask]
    breast = np.where(mask, np.maximum(img, 1), 0)

    side, detected, review = chest_wall_side(mask, hdr["image_laterality"])
    flipped = side == "right"
    if flipped:
        breast, mask_f = np.ascontiguousarray(breast[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])
    else:
        mask_f = mask
    x0, y0, x1, y1 = crop_box(mask_f, params["margin"])
    resized, mask_r, s = resize_masked(breast[y0:y1, x0:x1], mask_f[y0:y1, x0:x1], params["side"])
    nh, nw = resized.shape
    top, left = (params["side"] - nh) // 2, 0
    canvas = np.zeros((params["side"], params["side"]), np.uint16)
    canvas_mask = np.zeros(canvas.shape, bool)
    canvas[top : top + nh, left : left + nw] = resized
    canvas_mask[top : top + nh, left : left + nw] = mask_r

    meta = {
        **hdr,
        "padding_rule": padding_rule,
        "padding_frac": float(padding.mean()),
        **intensity,
        **mask_info,
        "tissue_min": int(tissue.min()),
        "tissue_max": int(tissue.max()),
        "tissue_clamped_to_1": int((tissue < 1).sum()),
        "max_valid_outside_mask": bool(not mask[my, mx]),
        "chest_wall_detected": detected,
        "chest_wall_side": side,
        "flipped": flipped,
        "laterality_review": bool(review),
        "crop_x0": int(x0), "crop_y0": int(y0), "crop_x1": int(x1), "crop_y1": int(y1),
        "scale": s,
        "scale_x": nw / (x1 - x0),
        "scale_y": nh / (y1 - y0),
        "resized_h": int(nh), "resized_w": int(nw),
        "pad_top": int(top), "pad_left": int(left),
        "out_spacing_mm": None if hdr["spacing_mm"] is None else hdr["spacing_mm"] / s,
        "canvas_tissue_min": int(canvas[canvas_mask].min()),
        "canvas_tissue_max": int(canvas[canvas_mask].max()),
        "canvas_mask_frac": float(canvas_mask.mean()),
        "params_hash": params_hash(params),
    }
    meta["boxes"] = box_rows(list(boxes), meta, canvas_mask)
    out = {"canvas": canvas, "canvas_mask": canvas_mask, "meta": meta}
    if keep:
        out.update(raw=raw, padding=padding, oriented=img, mask=mask)
    return out


def write_png(path: Path, image: np.ndarray) -> str:
    """Writes and re-reads; never overwrites a different file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if saved is not None and saved.dtype == image.dtype and np.array_equal(saved, image):
            return "exists"
        raise Incompatible(f"refusing to overwrite a different {path}")
    cv2.imwrite(str(path), image)
    saved = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if saved is None or saved.dtype != image.dtype or not np.array_equal(saved, image):
        path.unlink(missing_ok=True)
        raise Incompatible(f"png roundtrip failed {path.name}")
    return "written"


def output_paths(study_id: str, image_id: str, out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    stem = out_dir / study_id / image_id
    return stem.with_suffix(".png"), stem.parent / f"{image_id}_mask.png"


def convert_file(path: Path, boxes: list[dict] = (), out_dir: Path = OUT_DIR, params: dict = PARAMS) -> dict:
    """PNG16 and mask PNG (0/255) for one DICOM. Always recomputed: identical files are kept, a different one (other parameters) is refused."""
    png, mask_png = output_paths(path.parent.name, path.stem, out_dir)
    result = process(path, boxes, params)
    status = write_png(png, result["canvas"])
    write_png(mask_png, result["canvas_mask"].astype(np.uint8) * 255)
    return {**result["meta"], "status": status}


def finding_boxes(findings: pd.DataFrame) -> dict[str, list[dict]]:
    """Boxes of `finding_annotations.csv` by image; `finding_row` is the row in the original CSV."""
    boxed = findings.dropna(subset=BOX_COLUMNS)
    return {image_id: [{"finding_row": int(i), **{c: float(r[c]) for c in BOX_COLUMNS}} for i, r in d.iterrows()] for image_id, d in boxed.groupby("image_id")}


_JOB: dict = {}


def _work(path: Path) -> tuple[str, dict]:
    try:
        return "ok", convert_file(path, _JOB["boxes"].get(path.stem, ()), _JOB["out_dir"], _JOB["params"])
    except Exception as exc:
        return "error", {"study_id": path.parent.name, "image_id": path.stem, "error": f"{type(exc).__name__}: {exc}"}


def _init_worker() -> None:
    global _THREAD_LIMIT
    from threadpoolctl import threadpool_limits

    _THREAD_LIMIT = threadpool_limits(1)
    cv2.setNumThreads(0)


def convert_all(paths: list[Path], findings: pd.DataFrame, out_dir: Path = OUT_DIR, params: dict = PARAMS, n_workers: int = 12) -> None:
    """Converts every path (re-runnable: files already written are kept), re-reads every PNG and writes `manifest.parquet`, `boxes_1536.csv`,
    `verify.parquet` and `errors.jsonl` to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    _JOB.update(out_dir=out_dir, params=params, boxes=finding_boxes(findings))
    metas, errors = [], []
    t0 = time.time()
    with mp.get_context("fork").Pool(n_workers, initializer=_init_worker, maxtasksperchild=200) as pool:
        for i, (status, row) in enumerate(pool.imap_unordered(_work, paths, chunksize=4)):
            (metas if status == "ok" else errors).append(row)
            if status == "error":
                print(row["image_id"], row["error"], flush=True)
            if (i + 1) % 500 == 0:
                print(f"{i + 1}/{len(paths)} imágenes  {(i + 1) / (time.time() - t0):.1f} img/s", flush=True)
    with (out_dir / "errors.jsonl").open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(e) + "\n" for e in errors)
    manifest, boxes = tables(metas, findings)
    manifest.to_parquet(out_dir / "manifest.parquet", index=False)
    boxes.to_csv(out_dir / "boxes_1536.csv", index=False)
    verify_all(manifest, out_dir, n_workers).to_parquet(out_dir / "verify.parquet", index=False)
    print(f"listo: {len(metas)} imágenes, {len(errors)} errores en {(time.time() - t0) / 60:.1f} min")


def tables(metas: list[dict], findings: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One row per image (without the nested boxes) and one per transformed box joined to its original CSV row."""
    manifest = pd.DataFrame([{k: v for k, v in m.items() if k != "boxes"} for m in metas]).sort_values(["study_id", "image_id"], ignore_index=True)
    rows = [{**b, "image_id": m["image_id"]} for m in metas for b in m["boxes"]]
    moved = pd.DataFrame(rows, columns=["finding_row", "image_id", "x0", "y0", "x1", "y1", "clipped", "box_in_mask_frac"])
    moved = moved.rename(columns={c: f"{c}_1536" for c in ("x0", "y0", "x1", "y1")})
    boxes = findings.reset_index(names="finding_row").merge(moved.drop(columns="image_id"), on="finding_row", how="inner")
    return manifest, boxes


OUTPUT_FILES = ("manifest.parquet", "boxes_1536.csv", "verify.parquet", "errors.jsonl")


def outputs_status(out_dir: Path = OUT_DIR) -> str:
    """"completo" when the four files of `convert_all` are there, "ausente" when none is; a partial output raises."""
    present = [(out_dir / name).exists() for name in OUTPUT_FILES]
    if all(present):
        return "completo"
    if not any(present):
        return "ausente"
    raise Incompatible(f"{out_dir} incompleto (faltan {', '.join(n for n, p in zip(OUTPUT_FILES, present) if not p)}): volver a correr convert_all, que no pisa los PNG idénticos")


def load_outputs(out_dir: Path = OUT_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """`manifest` (with the re-read checks of `verify.parquet` and `deformation_px`), `boxes` and `errors`. Refuses a manifest and a verification
    that do not hold the same images once each, or a manifest written with other parameters."""
    if outputs_status(out_dir) != "completo":
        raise Incompatible(f"no hay salida de la conversión en {out_dir}")
    manifest, verified = pd.read_parquet(out_dir / "manifest.parquet"), pd.read_parquet(out_dir / "verify.parquet")
    if manifest.image_id.duplicated().any() or verified.image_id.duplicated().any() or set(manifest.image_id) != set(verified.image_id):
        raise Incompatible(f"manifest.parquet y verify.parquet de {out_dir} no tienen las mismas imágenes una vez cada una")
    if set(manifest.params_hash) != {params_hash(PARAMS)}:
        raise Incompatible(f"{out_dir} se escribió con otros parámetros ({sorted(set(manifest.params_hash))}); usar otro out_dir")
    manifest = manifest.merge(verified, on="image_id", validate="one_to_one")
    crop_w, crop_h = manifest.crop_x1 - manifest.crop_x0, manifest.crop_y1 - manifest.crop_y0
    manifest["deformation_px"] = np.maximum((manifest.resized_w - crop_w * manifest.scale).abs(), (manifest.resized_h - crop_h * manifest.scale).abs())
    errors = out_dir / "errors.jsonl"
    errors = pd.read_json(errors, lines=True) if errors.stat().st_size else pd.DataFrame(columns=["study_id", "image_id", "error"])
    return manifest, pd.read_csv(out_dir / "boxes_1536.csv"), errors


def load_png(study_id: str, image_id: str, out_dir: Path = OUT_DIR) -> tuple[np.ndarray, np.ndarray]:
    png, mask_png = output_paths(study_id, image_id, out_dir)
    return cv2.imread(str(png), cv2.IMREAD_UNCHANGED), cv2.imread(str(mask_png), cv2.IMREAD_UNCHANGED) > 0


def verify(study_id: str, image_id: str, out_dir: Path = OUT_DIR) -> dict:
    """Re-reads one written PNG and its mask: geometry, depth, background exactly 0, tissue >= 1, mask bounding box."""
    png, mask = load_png(study_id, image_id, out_dir)
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    return {
        "image_id": image_id,
        "png_shape": f"{png.shape[0]}x{png.shape[1]}",
        "png_dtype": str(png.dtype),
        "background_nonzero": int((png[~mask] != 0).sum()),
        "tissue_zero": int((png[mask] == 0).sum()),
        "png_max": int(png.max()),
        "mask_x0": int(cols[0]), "mask_x1": int(cols[-1]) + 1, "mask_y0": int(rows[0]), "mask_y1": int(rows[-1]) + 1,
    }


def _verify(args: tuple) -> dict:
    return verify(*args)


def verify_all(manifest: pd.DataFrame, out_dir: Path = OUT_DIR, n_workers: int = 12) -> pd.DataFrame:
    jobs = [(s, i, out_dir) for s, i in zip(manifest.study_id, manifest.image_id)]
    with mp.get_context("fork").Pool(n_workers, initializer=_init_worker) as pool:
        return pd.DataFrame(pool.map(_verify, jobs, chunksize=16))


def dicom_path(study_id: str, image_id: str) -> Path:
    return vindr.DICOM_DIR / study_id / f"{image_id}.dicom"


REVIEW_CSV = vindr.OUTPUT_DIR / "mask_review.csv"
REVIEW_DECISIONS = ("pendiente", "aceptar", "excluir", "corregir con otra VERSION")


def review_list(manifest: pd.DataFrame, path: Path = REVIEW_CSV) -> pd.DataFrame:
    """Every image with `mask_review`, its reason and the manual decision. The first run writes them as "pendiente"; later runs keep the
    decisions already written by hand and refuse when the flagged images changed. `mask_review` itself is never edited."""
    flagged = manifest[manifest.mask_review].sort_values(["device", "image_id"])
    table = pd.DataFrame({
        "image_id": flagged.image_id, "study_id": flagged.study_id, "device": flagged.device, "view": flagged.image_laterality + flagged.view_position,
        "motivo": np.where(flagged.skipped_uniform > 0, "componente uniforme salteada", "otra componente grande"),
        "second_component_ratio": flagged.second_component_ratio.round(3),
        "decision": "pendiente", "nota": "",
    }).reset_index(drop=True)
    if path.exists():
        saved = pd.read_csv(path, dtype={"nota": str}).fillna({"nota": ""})
        if set(saved.image_id) != set(table.image_id):
            raise Incompatible(f"{path} lista otras imágenes que el mask_review actual; revisar antes de reemplazarlo")
        if not saved.decision.isin(REVIEW_DECISIONS).all():
            raise Incompatible(f"{path} tiene decisiones fuera de {REVIEW_DECISIONS}")
        return table.drop(columns=["decision", "nota"]).merge(saved[["image_id", "decision", "nota"]], on="image_id", validate="one_to_one")
    table.to_csv(path, index=False)
    return table
