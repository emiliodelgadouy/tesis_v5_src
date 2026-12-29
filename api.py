"""Everything the pipeline notebooks use: `from src.api import *`."""

import importlib
import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

_IMPORT_NAMES = {"pillow": "PIL", "opencv-python-headless": "cv2", "scikit-learn": "sklearn"}
_PIPELINE_PACKAGES = {"numpy", "pandas", "matplotlib", "pillow", "opencv-python-headless", "scikit-learn", "pydicom", "pyarrow", "seaborn", "threadpoolctl"}


def _requirement_name(spec: str) -> str:
    """Distribution name of a requirements.txt line, without extras or version pins."""
    name = spec.split("#", 1)[0].strip()
    for sep in "[<>=!~":
        name = name.split(sep, 1)[0]
    return name.strip()


def _missing_requirements(req_path: Path) -> list[str]:
    """Requirement lines whose import is not available in this interpreter."""
    missing = []
    for raw in req_path.read_text().splitlines():
        spec = raw.split("#", 1)[0].strip()
        name = _requirement_name(spec)
        if name not in _PIPELINE_PACKAGES:
            continue
        module = _IMPORT_NAMES.get(name, name.replace("-", "_"))
        if importlib.util.find_spec(module) is None:
            missing.append(spec)
    return missing


def _ensure_requirements() -> None:
    """Installs missing packages from requirements.txt before the rest of the imports."""
    req_path = Path(__file__).resolve().parent / "requirements.txt"
    missing = _missing_requirements(req_path)
    if not missing:
        return
    print("Instalando dependencias faltantes:", ", ".join(missing))
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *missing]
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"No se pudieron instalar las dependencias de {req_path}.\n{result.stderr}")
    importlib.invalidate_caches()


_ensure_requirements()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython import get_ipython
from sklearn.decomposition import PCA

from . import assoc, cnn, colab, convert, gcs, intensity, pixels, splits, vindr
from .cnn import png_splits
from .vindr import OUTPUT_DIR, counts, uniques
from .views import FIGURES_DIR, bars, boxplots_by, density_lines, figure_notebook, figure_subfolder, heatmap, plot_brightest, plot_centroid, plot_effective_geometry, plot_monochrome, plot_normalized, plot_pack_pngs, plot_pairs, plot_pngs, plot_soft_clip, plot_steps, plot_voi_luts, show, show_checks, show_figure

pd.set_option("display.max_columns", 60, "display.width", 250)

def _ensure_imp_compat() -> None:
    """IPython autoreload still imports imp, removed in Python 3.12."""
    if "imp" in sys.modules:
        return
    imp = types.ModuleType("imp")
    imp.reload = importlib.reload
    sys.modules["imp"] = imp


_ipython = get_ipython()
if _ipython is not None:
    try:
        _ensure_imp_compat()
        if not any(name.endswith("autoreload") for name in _ipython.extension_manager.loaded):
            _ipython.run_line_magic("load_ext", "autoreload")
        _ipython.run_line_magic("autoreload", "2")
    except Exception as exc:
        print(f"Aviso: autoreload desactivado ({exc})")

__all__ = [
    "FIGURES_DIR",
    "OUTPUT_DIR",
    "PCA",
    "Path",
    "assoc",
    "bars",
    "boxplots_by",
    "cnn",
    "png_splits",
    "colab",
    "convert",
    "counts",
    "density_lines",
    "figure_notebook",
    "figure_subfolder",
    "gcs",
    "heatmap",
    "intensity",
    "json",
    "np",
    "pd",
    "pixels",
    "plot_brightest",
    "plot_centroid",
    "plot_effective_geometry",
    "plot_monochrome",
    "plot_normalized",
    "plot_pack_pngs",
    "plot_pairs",
    "plot_pngs",
    "plot_soft_clip",
    "plot_steps",
    "plot_voi_luts",
    "plt",
    "show",
    "show_checks",
    "show_figure",
    "splits",
    "uniques",
    "vindr",
]
