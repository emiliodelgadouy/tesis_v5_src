"""Everything the pipeline notebooks use: `from src.api import *`."""

import json
from pathlib import Path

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

_ipython = get_ipython()
if _ipython is not None and not any(name.endswith("autoreload") for name in _ipython.extension_manager.loaded):
    _ipython.run_line_magic("load_ext", "autoreload")
    _ipython.run_line_magic("autoreload", "2")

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
