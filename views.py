"""How the notebooks show tables and plots. Everything shown is also saved in `FIGURES_DIR/<notebook>/`."""

import os
import re
import textwrap
import unicodedata
from html import escape
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython import get_ipython
from IPython.display import HTML, display

from . import convert, intensity, pixels, vindr

FIGURES_DIR = vindr.PIPELINE_DIR / "figures"
_run: dict = {"count": None, "seen": {}, "notebook": None, "subfolder": None}


def _notebook_name(name: str) -> str:
    """Normalizes a notebook identifier (stem, filename or path) into a single folder name."""
    cleaned = Path(str(name).strip()).name.removesuffix(".ipynb")
    return cleaned or "sin_notebook"


def figure_notebook(name: str | None) -> None:
    """Sets the notebook folder under `FIGURES_DIR/<name>/` for the next outputs."""
    _run["notebook"] = _notebook_name(name) if name else None


def figure_subfolder(name: str | None) -> None:
    """Saves the next outputs in `FIGURES_DIR/<notebook>/<name>/`, so runs of one notebook with different settings (the 05 normalization) do not mix."""
    _run["subfolder"] = name


def slugify(text: str, max_len: int = 90) -> str:
    """Lowercase ASCII words joined by hyphens: accents are dropped and any other symbol is a separator."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:max_len].rstrip("-") or "sin-titulo"


def _notebook(notebook: str | None = None) -> str:
    if notebook:
        return _notebook_name(notebook)
    if _run["notebook"]:
        return _run["notebook"]
    ip = get_ipython()
    ns_nb = ip.user_ns.get("NOTEBOOK") if ip else None
    if isinstance(ns_nb, str) and ns_nb.strip():
        return _notebook_name(ns_nb)
    path = (ip.user_ns.get("__vsc_ipynb_file__") if ip else None) or os.environ.get("JPY_SESSION_NAME")
    return _notebook_name(path) if path else "sin_notebook"


def _stem(kind: str, title: str | None, notebook: str | None = None) -> Path:
    """Path without extension named `<kind>-<title slug>`. Re-runs overwrite the same file; repeated identical names in the same cell execution get `-2`, `-3`…"""
    ip = get_ipython()
    count = ip.execution_count if ip else None
    if count is None or _run["count"] != count:
        _run.update(count=count, seen={})
    folder = FIGURES_DIR / _notebook(notebook) / (_run["subfolder"] or "")
    base = slugify(f"{kind} {title or 'sin título'}")
    order = _run["seen"].get((folder, base), 0) + 1
    _run["seen"][folder, base] = order
    stem = folder / (base if order == 1 else f"{base}-{order}")
    folder.mkdir(parents=True, exist_ok=True)
    return stem


def _finish(fig, kind: str, title: str | None, notebook: str | None = None) -> None:
    fig.savefig(_stem(kind, title, notebook=notebook).with_suffix(".png"), dpi=150, bbox_inches="tight")
    plt.show()


def show_figure(fig, title: str | None = None, *, notebook: str | None = None) -> None:
    """Shows and saves a figure drawn in the notebook; the file is named after `title`, else the suptitle, else the first axes title."""
    title = title or fig.get_suptitle() or next((t for ax in fig.axes if (t := ax.get_title())), None)
    _finish(fig, "figura", title, notebook=notebook)


def _label(value) -> str:
    return " · ".join(map(str, value)) if isinstance(value, tuple) else str(value)


# Transparent backgrounds and inherited text color so the table follows the light or dark notebook theme.
_FONT = 'font-family: "DejaVu Sans", Arial, sans-serif; color: inherit'
_CELL = "padding: 4px 10px; border: 1px solid rgba(128, 128, 128, 0.3); font-size: 12px; white-space: nowrap; color: inherit"
_HEADER = "background: #2171b5; color: white; font-weight: normal; vertical-align: bottom; border-color: #2171b5"
_ROW_LABEL = "background: rgba(66, 146, 198, 0.2)"
_VALUE = "background: transparent"


def _format(value) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(_format(v) for v in value) or "—"
    if value is None or (not isinstance(value, dict) and pd.isna(value)):
        return "—"
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        return f"{int(value):,}" if float(value).is_integer() else f"{float(value):,}"
    return str(value)


def _numeric(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def show(df: pd.DataFrame | pd.Series, title: str | None = None, *, notebook: str | None = None) -> None:
    """A table in the blues of `heatmap`: column labels in dark blue, row labels in light blue and the
    title on top; values keep the notebook background. Row labels are the index or, without one, the leading text columns.
    """
    df = df.to_frame() if isinstance(df, pd.Series) else df.copy()
    if not isinstance(df.index, pd.RangeIndex) or any(df.index.names):
        n_keys = df.index.nlevels
        df = df.reset_index().rename(columns={"index": ""})
    else:
        n_keys = next((i for i in range(df.shape[1]) if _numeric(df.iloc[:, i])), 0)
    df.columns = [_label(c) for c in df.columns]
    align = ["right" if i >= n_keys and _numeric(df.iloc[:, i]) else "left" for i in range(df.shape[1])]

    def cell(i: int, row: int) -> str:
        style = _ROW_LABEL if i < n_keys else _VALUE
        return f"<td style='{_CELL}; {style}; text-align: {align[i]}'>{escape(_format(df.iat[row, i]))}</td>"

    head = "".join(f"<th style='{_CELL}; {_HEADER}; text-align: {align[i]}'>{escape(c)}</th>" for i, c in enumerate(df.columns))
    body = "".join("<tr>" + "".join(cell(i, row) for i in range(df.shape[1])) + "</tr>" for row in range(len(df)))
    caption = f"<div style='font-size: 14px; text-align: center; margin: 0 0 12px'>{escape(title)}</div>" if title else ""
    table = f"<table style='border-collapse: collapse; margin: 0 auto; color: inherit; font-family: inherit'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    html = f"<div style='{_FONT}; display: inline-block; margin: 6px 0'>{caption}{table}</div>"
    stem = _stem("tabla", title, notebook=notebook)
    df.to_csv(stem.with_suffix(".csv"), index=False)
    stem.with_suffix(".html").write_text(f"<!doctype html><meta charset='utf-8'><title>{escape(title or '')}</title>{html}", encoding="utf-8")
    display(HTML(html))


def show_checks(checks: pd.Series, title: str, expected: dict | None = None, *, notebook: str | None = None) -> None:
    """Shows each check with its expected count (0 unless `expected` says otherwise; None means informative only) and raises when one differs."""
    wanted = [(expected or {}).get(k, 0) for k in checks.index]
    table = pd.DataFrame({"n": checks, "esperado": ["informativo" if e is None else str(e) for e in wanted]}, index=checks.index)
    table["cumple"] = [e is None or n == e for n, e in zip(checks, wanted)]
    show(table.rename_axis(checks.index.name or "chequeo"), title, notebook=notebook)
    if not table.cumple.all():
        raise convert.Incompatible(f"{title}: no se cumple {', '.join(f'{k} ({n})' for k, n in table.n[~table.cumple].items())}")


def heatmap(counts: pd.DataFrame, title: str | None = None, normalize: str | None = None, percent: bool | None = None, totals: bool = True, fmt: str | None = None, cmap: str = "Blues", center: float | None = None, *, notebook: str | None = None) -> None:
    """Annotated heatmap of a 2D table of counts (no margins).

    `normalize="index"` or `"columns"` shows the share within each row or column. With `totals`, each
    row and column label carries its count. The axis names of `counts` become the axis labels.
    For a table that is not counts (correlations), pass `totals=False`, its `fmt` and, if it has a sign, a
    diverging `cmap` with `center=0`.
    """
    values = counts
    if normalize == "index":
        values = counts.div(counts.sum(axis=1), axis=0)
    elif normalize == "columns":
        values = counts.div(counts.sum(axis=0), axis=1)
    percent = normalize is not None if percent is None else percent
    rows = [_label(r) for r in values.index]
    cols = [textwrap.fill(_label(c), 14) for c in values.columns]
    if totals:
        rows = [f"{r}  (n={n:,})" for r, n in zip(rows, counts.sum(axis=1))]
        cols = [f"{c}\n(n={n:,})" for c, n in zip(cols, counts.sum(axis=0))]
    h, w = values.shape
    # ~0.08 in per character at fontsize 9: the row labels take their own width and every column fits its longest label line.
    col_width = max(1.3, 0.08 * max(len(line) for c in cols for line in c.split("\n")) + 0.3)
    row_width = 0.08 * max(len(r) for r in rows) + 0.6
    fig, ax = plt.subplots(figsize=(col_width * w + row_width, 0.45 * h + 0.25 * max(c.count("\n") for c in cols) + 1.2))
    sns.heatmap(
        values.astype(float), ax=ax, annot=True, fmt=fmt or (".1%" if percent else ",.0f"), cmap=cmap, center=center, cbar=False,
        linewidths=0.5, linecolor="white", annot_kws={"fontsize": 9}, xticklabels=cols, yticklabels=rows,
    )
    ax.set_xlabel(" · ".join(str(n).replace("_", " ") for n in values.columns.names if n) or None)
    ax.set_ylabel(" · ".join(str(n).replace("_", " ") for n in values.index.names if n) or None)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.tick_params(axis="both", length=0, labelsize=9)
    plt.setp(ax.get_yticklabels(), rotation=0)
    plt.setp(ax.get_xticklabels(), rotation=0)
    if title:
        fig.suptitle(title, fontsize=11, y=1.0)
    fig.tight_layout()
    _finish(fig, "heatmap", title, notebook=notebook)


def _axis_name(index: pd.Index) -> str | None:
    return " · ".join(str(n).replace("_", " ") for n in index.names if n) or None


def bars(counts: pd.DataFrame | pd.Series, title: str | None = None, normalize: str | None = None, stacked: bool = False, horizontal: bool = True, log: bool = False, cmap: str = "tab10", value_label: str | None = None, *, notebook: str | None = None) -> None:
    """Bar chart of a table of counts: one bar group (or stacked bar) per row, one bar (or segment) per column.

    `normalize="index"` turns each row into shares that add up to 100 %, so rows of very different
    size can be compared; the row labels then carry their count. A Series gives one bar per value.
    Use a sequential `cmap` (`"viridis"`) when the columns are ordered (BI-RADS, density).
    """
    table = counts.to_frame() if isinstance(counts, pd.Series) else counts
    values = 100 * table.div(table.sum(axis=1), axis=0) if normalize == "index" else table.copy()
    rows = [_label(r) for r in table.index]
    values.index = [f"{r}  (n={n:,.0f})" for r, n in zip(rows, table.sum(axis=1))] if normalize == "index" else rows
    values.columns = [_label(c) for c in table.columns]
    h, w = values.shape
    single = w == 1
    per_row = 1 if stacked or single else 1 + 0.6 * (w - 1)
    length = 0.3 * h * per_row + 1.3
    fig, ax = plt.subplots(figsize=(9, length) if horizontal else (max(5.0, 1.2 * length), 4))
    if single:
        colors = ["#4c72b0"]
    elif cmap == "tab10":
        colors = [plt.get_cmap(cmap)(i % 10) for i in range(w)]
    else:
        colors = [plt.get_cmap(cmap)(0.1 + 0.8 * i / max(w - 1, 1)) for i in range(w)]
    (values.iloc[::-1] if horizontal else values).plot(
        kind="barh" if horizontal else "bar", stacked=stacked, ax=ax, color=colors, width=0.8, legend=False,
        logx=log and horizontal, logy=log and not horizontal,
    )
    for container in ax.containers:
        labels = ["" if not v or (stacked and v < (4 if normalize else 0.04 * values.sum(axis=1).max())) else f"{v:.0f}%" if normalize else f"{v:,.0f}" for v in container.datavalues]
        r, g, b, _ = container.patches[0].get_facecolor()
        color = "white" if stacked and 0.299 * r + 0.587 * g + 0.114 * b < 0.5 else "black"
        ax.bar_label(container, labels=labels, label_type="center" if stacked else "edge", fontsize=7, padding=0 if stacked else 2, color=color)
    (ax.set_xlabel if horizontal else ax.set_ylabel)(value_label or ("% de la fila" if normalize else "n"))
    (ax.set_ylabel if horizontal else ax.set_xlabel)(_axis_name(table.index))
    if not horizontal:
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    ax.tick_params(labelsize=8)
    if not single:
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles, labels, title=_axis_name(table.columns), fontsize=7, title_fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    if title:
        ax.set_title(title, fontsize=11)
    fig.tight_layout()
    _finish(fig, "barras", title, notebook=notebook)


def _window(img: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Display only: p1–p99.9 inside `region`, zero outside."""
    lo, hi = np.percentile(img[region], [1, 99.9])
    return np.clip((img.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1) * region


def _boxes(ax, boxes: list[dict]) -> None:
    for b in boxes:
        ax.add_patch(plt.Rectangle((b["x0"], b["y0"]), b["x1"] - b["x0"], b["y1"] - b["y0"], fill=False, color="lime", lw=1))


def plot_monochrome(siemens_row, planmed_row, title: str = "MONOCHROME2 frente a MONOCHROME1 (cruda e invertida)", *, notebook: str | None = None) -> None:
    """Side-by-side comparison of a MONOCHROME2 image (Siemens) and a MONOCHROME1 image (Planmed) raw and inverted."""
    raw_s, hdr_s = convert.read(convert.dicom_path(siemens_row.study_id, siemens_row.image_id))
    valid_s = ~convert.padding_mask(raw_s, hdr_s)[0]

    raw_p, hdr_p = convert.read(convert.dicom_path(planmed_row.study_id, planmed_row.image_id))
    valid_p = ~convert.padding_mask(raw_p, hdr_p)[0]
    oriented_p, _ = convert.orient(raw_p, valid_p, hdr_p)
    oriented_p_disp = np.clip(oriented_p, 0, None)

    panels = [
        (
            raw_s[::4, ::4],
            0,
            float(np.percentile(raw_s[valid_s], 99.5)),
            f"Siemens · MONOCHROME2 (cruda)\n{siemens_row.image_id[:8]}… · fondo = {hdr_s['pixel_padding_value']:,}",
        ),
        (
            raw_p[::4, ::4],
            float(np.percentile(raw_p[valid_p], 0.5)),
            float(hdr_p["pixel_padding_value"]),
            f"Planmed · MONOCHROME1 (cruda, sin invertir)\n{planmed_row.image_id[:8]}… · fondo = {hdr_p['pixel_padding_value']:,}",
        ),
        (
            oriented_p_disp[::4, ::4],
            0,
            float(np.percentile(oriented_p_disp[valid_p], 99.5)),
            f"Planmed · invertida ({hdr_p['pixel_padding_value']:,} − crudo)\n{planmed_row.image_id[:8]}… · fondo = 0",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, (img, vmin, vmax, panel_title) in zip(axes, panels):
        im = ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        ax.set_title(panel_title, fontsize=9)
        ax.set(xticks=[], yticks=[])
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _finish(fig, "monocromo", title, notebook=notebook)


def plot_voi_luts(row, title: str = "Efecto visual de las VOI LUT en Siemens", *, notebook: str | None = None) -> None:
    """Shows one DICOM raw (without VOI LUT) alongside each of its VOI LUT presets on the same gray scale."""
    raw, bits_stored, voi_luts = vindr.read_voi_luts(convert.dicom_path(row.study_id, row.image_id))
    small = raw[::4, ::4]
    max_raw = (1 << bits_stored) - 1
    panels = [("Cruda (sin VOI LUT)", small, max_raw)] + [
        (name, lut[np.clip(small.astype(np.int64) - first_mapped, 0, len(lut) - 1)], (1 << n_bits) - 1)
        for name, lut, first_mapped, n_bits in voi_luts
    ]
    n_cols = 3
    n_rows = -(-len(panels) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.5 * n_cols, 3.8 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, (panel_title, img, vmax) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=vmax)
        ax.set_title(panel_title, fontsize=9)
        ax.set_axis_on()
        ax.set(xticks=[], yticks=[])
    fig.suptitle(f"{title} ({row.image_id[:8]}…, escala 0–{max_raw:,})", fontsize=11)
    fig.tight_layout()
    _finish(fig, "voi-lut", title, notebook=notebook)


def plot_effective_geometry(rows: pd.DataFrame, title: str = "Ejemplo visual de geometría efectiva por equipo", *, notebook: str | None = None) -> None:
    """Two-row visual guide per device: top shows declared padding (`padding_frac`), the non-padding bounding box (`valid_width × valid_height`)
    and the 5 px outer frame (`border5_mean`); bottom shows the non-padding intensity histogram with the `[p0.1, p99.9]` span (`useful_bits`)."""
    from matplotlib.patches import Patch

    step = 4
    n = len(rows)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 7.2), squeeze=False, gridspec_kw={"height_ratios": [1.55, 1.0]})
    for col, r in enumerate(rows.itertuples()):
        ax_img, ax_hist = axes[0, col], axes[1, col]
        img, padding = pixels.load(r.study_id, r.image_id)
        valid = ~padding

        # Top panel: spatial geometry (padding_frac, valid_width x valid_height, border5_mean frame)
        shown = _window(img, valid)[::step, ::step]
        pad_small = padding[::step, ::step]
        overlay = np.zeros((*pad_small.shape, 4), dtype=np.float32)
        overlay[pad_small] = (0.13, 0.44, 0.71, 0.30)
        ax_img.imshow(shown, cmap="gray")
        ax_img.imshow(overlay)
        w, h = int(r.valid_x1 - r.valid_x0), int(r.valid_y1 - r.valid_y0)
        ax_img.add_patch(plt.Rectangle((r.valid_x0 / step, r.valid_y0 / step), w / step, h / step, fill=False, edgecolor="#e63946", lw=1.6, ls="--"))
        h_s, w_s = shown.shape
        ax_img.add_patch(plt.Rectangle((0.5, 0.5), w_s - 1, h_s - 1, fill=False, edgecolor="#ffb703", lw=2.8))
        ax_img.set(xticks=[], yticks=[])
        ax_img.set_title(
            f"{r.device} · {r.ImageLaterality}{r.ViewPosition} ({r.image_id[:8]}…)\n"
            f"matriz {int(r.Columns):,} × {int(r.Rows):,} · válido {w:,} × {h:,}\n"
            f"padding_frac = {r.padding_frac:.1%} · border5_mean = {r.border5_mean:,.0f}",
            fontsize=8,
        )

        # Bottom panel: non-padding intensity histogram with [p0.1, p99.9] span -> useful_bits
        p_lo, p_hi = float(r.valid_p0_1), float(r.valid_p99_9)
        span = int(round(p_hi - p_lo))
        margin = 0.18 * max(span, 1)
        x_lo, x_hi = max(0.0, p_lo - margin), p_hi + margin
        vals = img[valid]
        counts, _, _ = ax_hist.hist(vals, bins=70, range=(x_lo, x_hi), color="#4c72b0", alpha=0.85)
        ymax = float(counts.max()) if counts.size else 1.0
        ax_hist.axvspan(p_lo, p_hi, color="#2a9d8f", alpha=0.16, zorder=0)
        ax_hist.axvline(p_lo, color="#2a9d8f", lw=1.2, ls="--")
        ax_hist.axvline(p_hi, color="#2a9d8f", lw=1.2, ls="--")
        y_arr = ymax * 1.10
        ax_hist.annotate("", xy=(p_hi, y_arr), xytext=(p_lo, y_arr), arrowprops={"arrowstyle": "<->", "color": "#2a9d8f", "lw": 1.3})
        ax_hist.text((p_lo + p_hi) / 2, ymax * 1.15, f"p0,1–p99,9: {span:,}", ha="center", va="bottom", fontsize=7, color="#1d6f65")
        ax_hist.set_ylim(0, ymax * 1.32)
        ax_hist.set_yticks([])
        ax_hist.set_xlabel("intensidad sin padding (orientada)", fontsize=8)
        ax_hist.tick_params(axis="x", labelsize=7)
        ax_hist.spines[["top", "right", "left"]].set_visible(False)
        ax_hist.set_title(f"useful_bits = log₂({span + 1:,}) = {r.useful_bits:.2f} bits", fontsize=8)
    axes[1, 0].set_ylabel("frecuencia", fontsize=8)

    handles = [
        Patch(facecolor=(0.13, 0.44, 0.71, 0.35), edgecolor="none", label="padding declarado (padding_frac)"),
        Patch(facecolor="none", edgecolor="#e63946", lw=1.6, ls="--", label="rectángulo sin padding (valid_width × valid_height)"),
        Patch(facecolor="none", edgecolor="#ffb703", lw=2.4, label="marco exterior de 5 px (border5_mean)"),
        Patch(facecolor=(0.16, 0.62, 0.56, 0.25), edgecolor="#2a9d8f", lw=1.2, ls="--", label="rango p0,1–p99,9 sin padding (useful_bits)"),
    ]
    fig.suptitle(title, fontsize=11)
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    _finish(fig, "geometria-efectiva", title, notebook=notebook)


def plot_centroid(rows: pd.DataFrame, title: str = "Ejemplo visual del centroide de intensidad (casos normales y excepciones)", *, notebook: str | None = None) -> None:
    """Shows oriented DICOMs without padding with the horizontal midline (x = 0.5) and the intensity centroid marked."""
    from matplotlib.lines import Line2D

    step = 4
    fig, axes = plt.subplots(1, len(rows), figsize=(3.4 * len(rows), 4.6), squeeze=False)
    for ax, r in zip(axes[0], rows.itertuples()):
        img, padding = pixels.load(r.study_id, r.image_id)
        shown = _window(img, ~padding)[::step, ::step]
        h_s, w_s = shown.shape
        cx, cy = r.centroid_x * w_s, r.centroid_y * h_s
        ax.imshow(shown, cmap="gray")
        ax.axvline(0.5 * w_s, color="#00b4d8", lw=1.4, ls="--")
        ax.axvline(cx, color="#e63946", lw=1.2, ls=":")
        ax.plot(cx, cy, marker="o", ms=8, mfc="none", mec="#e63946", mew=1.8)
        ax.plot(cx, cy, marker="+", ms=11, color="#e63946", mew=1.6)
        ok = r.centroid_side == r.ImageLaterality
        tag = "coincide" if ok else "opuesto"
        ax.set(xticks=[], yticks=[])
        title_kw = {"fontsize": 8.5} if ok else {"fontsize": 8.5, "color": "#b00020"}
        ax.set_title(
            f"{r.device} · {r.ImageLaterality}{r.ViewPosition} ({r.image_id[:8]}…)\n"
            f"centroid_x = {r.centroid_x:.3f} → {r.centroid_side} ({tag})",
            **title_kw,
        )
    handles = [
        Line2D([0], [0], color="#00b4d8", lw=1.4, ls="--", label="mitad horizontal (x = 0,5: L a la izq., R a la der.)"),
        Line2D([0], [0], color="#e63946", lw=1.2, ls=":", marker="+", ms=9, mew=1.6, label="centroide de intensidad sin padding (centroid_x, centroid_y)"),
    ]
    fig.suptitle(title, fontsize=11)
    fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    _finish(fig, "centroide", title, notebook=notebook)


def plot_steps(rows: pd.DataFrame, title: str, *, notebook: str | None = None) -> None:
    """One image per row: the oriented DICOM, the declared padding, the breast mask contour and the final PNG with its boxes."""
    boxes = convert.finding_boxes(vindr.load_csvs()[1])
    fig, axes = plt.subplots(len(rows), 4, figsize=(12, 3.5 * len(rows)), squeeze=False)
    for ax_row, r in zip(axes, rows.itertuples()):
        out = convert.process(convert.dicom_path(r.study_id, r.image_id), boxes.get(r.image_id, ()), keep=True)
        m, valid = out["meta"], ~out["padding"]
        shown = _window(out["oriented"], valid)[::4, ::4]
        ax_row[0].imshow(shown, cmap="gray")
        ax_row[1].imshow(out["padding"][::4, ::4], cmap="gray", vmin=0, vmax=1)
        ax_row[2].imshow(shown, cmap="gray")
        ax_row[2].contour(out["mask"][::4, ::4], levels=[0.5], colors="red", linewidths=0.8)
        ax_row[3].imshow(_window(out["canvas"], out["canvas_mask"]), cmap="gray")
        _boxes(ax_row[3], m["boxes"])
        ax_row[0].set_title(f"{m['device']} · {m['image_laterality']}{m['view_position']}\n{r.image_id[:8]}…", fontsize=8)
        ax_row[1].set_title(f"padding '{m['padding_rule']}' · {m['padding_frac']:.0%}", fontsize=8)
        ax_row[2].set_title(f"máscara {m['mask_frac']:.0%} · uniformes salteadas: {m['skipped_uniform']}\nfuera de la máscara: {m['valid_outside_mask_frac']:.1%} de lo válido · 2.ª componente {m['second_component_ratio']:.0%}", fontsize=8)
        ax_row[3].set_title(f"PNG {'espejada' if m['flipped'] else 'sin espejo'} · escala {m['scale']:.3f} · {m['resized_w']}×{m['resized_h']}\n{m['intensity']} · tejido {m['canvas_tissue_min']}–{m['canvas_tissue_max']}", fontsize=8)
        for ax in ax_row:
            ax.set(xticks=[], yticks=[])
    fig.suptitle(title, fontsize=11, y=1.0)
    fig.tight_layout()
    _finish(fig, "pasos", title, notebook=notebook)


def plot_pngs(rows: pd.DataFrame, boxes: pd.DataFrame, title: str, n_cols: int = 4, *, notebook: str | None = None) -> None:
    """The written PNGs of `rows` (rows of the manifest) with their transformed boxes from `boxes_1536.csv`."""
    n_rows = -(-len(rows) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.7 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, r in zip(axes.ravel(), rows.itertuples()):
        png, mask = convert.load_png(r.study_id, r.image_id)
        ax.imshow(_window(png, mask), cmap="gray")
        _boxes(ax, boxes[boxes.image_id == r.image_id].rename(columns=lambda c: c.removesuffix("_1536")).to_dict("records"))
        ax.set_title(f"{r.device} · {r.image_laterality}{r.view_position}{' · espejada' if r.flipped else ''}\n{r.image_id[:8]}…", fontsize=7)
        ax.set_axis_on()
        ax.set(xticks=[], yticks=[])
    fig.suptitle(title, fontsize=11, y=1.0)
    fig.tight_layout()
    _finish(fig, "pngs", title, notebook=notebook)


def plot_pack_pngs(rows: pd.DataFrame, root: Path, boxes: pd.DataFrame, title: str, n_cols: int = 4, *, notebook: str | None = None) -> None:
    """PNG16 and boxes from an extracted zip (`images.csv` rows with columns `png`, `mask`, `laterality`)."""
    n_rows = -(-len(rows) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.2 * n_cols, 3.7 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, r in zip(axes.ravel(), rows.itertuples()):
        png = cv2.imread(str(Path(root) / r.png), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(Path(root) / r.mask), cv2.IMREAD_UNCHANGED) > 0
        ax.imshow(_window(png, mask), cmap="gray")
        found = boxes[boxes.image_id == r.image_id].rename(columns=lambda c: c.removesuffix("_1536"))
        _boxes(ax, found.to_dict("records"))
        ax.set_title(f"{r.device} · {r.laterality}{r.view_position}{' · espejada' if r.flipped else ''}\n{r.image_id[:8]}…", fontsize=7)
        ax.set_axis_on()
        ax.set(xticks=[], yticks=[])
    fig.suptitle(title, fontsize=11, y=1.0)
    fig.tight_layout()
    _finish(fig, "pngs", title, notebook=notebook)


def plot_brightest(rows: pd.DataFrame, title: str, mode: str | None = None, n_cols: int = 4, *, notebook: str | None = None) -> None:
    """Each image with its brightest pixel circled in red, contrast between p1 and p99.9 of its region: the oriented DICOM without padding
    (`mode=None`, rows of the DICOM pass) or the PNG in one of `intensity.MODES` inside the mask (rows of a PNG pass). Rows need `max_pixels`."""
    n_rows = -(-len(rows) // n_cols)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3 * n_cols, 3.8 * n_rows), squeeze=False)
    for ax in axes.ravel():
        ax.set_axis_off()
    for ax, r in zip(axes.ravel(), rows.itertuples()):
        if mode is None:
            img, padding = pixels.load(r.study_id, r.image_id)
            region = ~padding
        else:
            img, region = intensity.load_as(r.study_id, r.image_id, mode)
        ax.imshow(_window(img, region), cmap="gray")
        ax.add_patch(plt.Circle((r.max_x, r.max_y), 0.035 * img.shape[0], color="red", fill=False, lw=1.5))
        ax.set(xticks=[], yticks=[])
        ax.set_axis_on()
        ax.set_title(f"{r.device}\n{r.ImageLaterality}{r.ViewPosition} · {r.breast_birads} · máx en {r.max_pixels:,} px\n{r.image_id[:8]}…", fontsize=7)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _finish(fig, "maximo", title, notebook=notebook)


def plot_pairs(rows: pd.DataFrame, title: str, *, notebook: str | None = None) -> None:
    """One image per row, as written: the PNG16, its mask PNG and the mask contour over the PNG (same canvas, both already mirrored)."""
    fig, axes = plt.subplots(len(rows), 3, figsize=(9, 3.2 * len(rows)), squeeze=False)
    for ax_row, r in zip(axes, rows.itertuples()):
        png, mask = convert.load_png(r.study_id, r.image_id)
        shown = _window(png, mask)
        ax_row[0].imshow(shown, cmap="gray")
        ax_row[1].imshow(mask, cmap="gray", vmin=0, vmax=1)
        ax_row[2].imshow(shown, cmap="gray")
        ax_row[2].contour(mask, levels=[0.5], colors="red", linewidths=0.8)
        ax_row[0].set_title(f"{r.device} · {r.image_laterality}{r.view_position}{' · espejada' if r.flipped else ''}\n{r.image_id[:8]}….png", fontsize=8)
        ax_row[1].set_title(f"{r.image_id[:8]}…_mask.png\nmama {r.canvas_mask_frac:.0%} del lienzo", fontsize=8)
        ax_row[2].set_title("contorno de la máscara sobre el PNG", fontsize=8)
        for ax in ax_row:
            ax.set(xticks=[], yticks=[])
    fig.suptitle(title, fontsize=11, y=1.0)
    fig.tight_layout()
    _finish(fig, "pares", title, notebook=notebook)


def plot_soft_clip(norm: dict, title: str, *, notebook: str | None = None) -> None:
    """The saved transformation of each device: y against the PNG16 intensity around [L, U], and every device on the whole domain (log scale)."""
    bounds, m = norm["bounds"], norm["params"]["margin"]
    fig, axes = plt.subplots(1, len(bounds) + 1, figsize=(3.4 * (len(bounds) + 1), 3.4))
    for ax, (device, b) in zip(axes, bounds.items()):
        x = np.linspace(1, b["U"] + 0.6 * (b["U"] - b["L"]), 2000)
        ax.plot(x, intensity.soft_clip(x, b, m), color="#4c72b0", lw=1.2)
        ax.plot(x, m + b["k"] * (x - b["L"]), color="gray", lw=0.8, ls=":", label="lineal sin colas")
        for v in (b["L"], b["U"]):
            ax.axvline(v, color="red", lw=0.8, ls="--")
        ax.set(ylim=(-0.02, 1.15), title=f"{device}\nL = {b['L']:,.0f} · U = {b['U']:,.0f}", xlabel="intensidad del PNG16")
        ax.title.set_fontsize(8)
    axes[0].set_ylabel("y")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left")
    x = np.geomspace(1, norm["params"]["domain"][1], 4000)
    for device, b in bounds.items():
        axes[-1].plot(x, intensity.soft_clip(x, b, m), lw=1, label=device)
    axes[-1].set(xscale="log", title="dominio completo (eje x logarítmico)", xlabel="intensidad del PNG16")
    axes[-1].title.set_fontsize(8)
    axes[-1].legend(fontsize=6, frameon=False)
    for ax in axes:
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _finish(fig, "soft-clip", title, notebook=notebook)


def plot_normalized(rows: pd.DataFrame, norm: dict, title: str, raw_max: int = 16383, *, notebook: str | None = None) -> None:
    """One image per row: the original PNG16 and the normalized one, each on a fixed gray scale shared by every image (0–`raw_max` and 0–65535,
    no window), and the histogram of y over the mask with the linear part [margin, 1 - margin] marked."""
    m = norm["params"]["margin"]
    fig, axes = plt.subplots(len(rows), 3, figsize=(12, 3.6 * len(rows)), squeeze=False, gridspec_kw={"width_ratios": [1, 1, 1.4]})
    for ax_row, r in zip(axes, rows.itertuples()):
        png, mask = intensity.load(r.study_id, r.image_id, normalized=False)
        out, _ = intensity.load(r.study_id, r.image_id)
        b = norm["bounds"][r.device]
        ax_row[0].imshow(png, cmap="gray", vmin=0, vmax=raw_max)
        ax_row[0].set_title(f"{r.device} · {r.image_laterality}{r.view_position} · {r.image_id[:8]}…\noriginal, escala fija 0–{raw_max:,}", fontsize=8)
        ax_row[1].imshow(out, cmap="gray", vmin=0, vmax=65535)
        ax_row[1].set_title(f"normalizada, escala fija 0–65.535\nL = {b['L']:,.0f} · U = {b['U']:,.0f}", fontsize=8)
        for ax in ax_row[:2]:
            ax.set(xticks=[], yticks=[])
        y = intensity.decode(out[mask])
        ax_row[2].hist(y, bins=np.linspace(0, 1, 201), color="#4c72b0", log=True)
        for v in (m, 1 - m):
            ax_row[2].axvline(v, color="red", lw=0.8, ls="--")
        ax_row[2].set_title(f"y sobre la máscara: {y.min():.3f} a {y.max():.3f} · fuera de [L, U]: {((png[mask] < b['L']) | (png[mask] > b['U'])).mean():.2%}", fontsize=8)
        ax_row[2].set_xlabel("y", fontsize=8)
        ax_row[2].tick_params(labelsize=7)
        ax_row[2].spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, fontsize=11, y=1.0)
    fig.tight_layout()
    _finish(fig, "normalizadas", title, notebook=notebook)


def density_lines(edges: np.ndarray, hists: dict, title: str, xlabel: str, *, notebook: str | None = None) -> None:
    """One density line per group from histograms on the same `edges`, in linear and logarithmic scale."""
    centers, width = (edges[:-1] + edges[1:]) / 2, np.diff(edges)
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    for name, h in hists.items():
        density = h / h.sum() / width
        for ax in axes:
            ax.plot(centers, density, lw=1, label=f"{name} (n = {int(h.sum()):,} px)")
    axes[1].set_yscale("log")
    for ax, scale in zip(axes, ("lineal", "logarítmica")):
        ax.set(xlabel=xlabel, ylabel=f"densidad (escala {scale})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _finish(fig, "densidad", title, notebook=notebook)


def boxplots_by(df: pd.DataFrame, columns: list[str], by: str = "device", log=(), title: str | None = None, labels: dict | None = None, *, notebook: str | None = None) -> None:
    """One boxplot panel per column, one box per value of `by`; `labels` maps column names to panel titles."""
    if isinstance(df[by].dtype, pd.CategoricalDtype):
        groups = [g for g in df[by].cat.categories if (df[by] == g).any()]
    else:
        groups = sorted(df[by].dropna().unique())
    fig, axes = plt.subplots(1, len(columns), figsize=(max(3.6, 0.5 * len(groups) + 1) * len(columns), 3.6), squeeze=False)
    for ax, col in zip(axes[0], columns):
        ax.boxplot([df.loc[df[by] == g, col].dropna().astype(float) for g in groups], showfliers=False)
        ax.set_xticks(range(1, len(groups) + 1), groups, rotation=35, ha="right", fontsize=8)
        ax.set_title((labels or {}).get(col, col), fontsize=9)
        if col in log:
            ax.set_yscale("log")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    _finish(fig, "boxplot", title or f"{', '.join((labels or {}).get(c, c) for c in columns)} por {by}", notebook=notebook)


def self_test() -> None:
    """In-memory checks on notebook folder resolution, explicit overrides and PNG saving."""
    import tempfile

    old_dir, old_run, old_show = FIGURES_DIR, dict(_run), plt.show
    try:
        with tempfile.TemporaryDirectory() as tmp:
            globals()["FIGURES_DIR"] = Path(tmp)
            _run.update(count=None, seen={}, notebook=None, subfolder=None)
            plt.show = lambda *a, **kw: None

            figure_notebook("01_prueba.ipynb")
            assert _notebook() == "01_prueba"
            for _ in range(2):
                fig, ax = plt.subplots()
                ax.plot([0, 1], [0, 1])
                show_figure(fig, "Curva de prueba")
                plt.close(fig)
            assert (Path(tmp) / "01_prueba" / "figura-curva-de-prueba.png").is_file()
            assert not (Path(tmp) / "01_prueba" / "figura-curva-de-prueba-2.png").exists()

            figure_subfolder("modo_x")
            fig2, ax2 = plt.subplots()
            ax2.plot([0, 1], [1, 0])
            show_figure(fig2, "Otra curva", notebook="02_override")
            plt.close(fig2)
            assert (Path(tmp) / "02_override" / "modo_x" / "figura-otra-curva.png").is_file()
    finally:
        globals()["FIGURES_DIR"] = old_dir
        _run.clear()
        _run.update(old_run)
        plt.show = old_show
    print("pruebas de vistas: ok")
