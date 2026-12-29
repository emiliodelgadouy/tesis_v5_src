"""Fachada de imports para ``multirun.ipynb``.

Reexporta en un unico lugar lo que el notebook usa de `src`:

    from src.notebook_api import *

Llamar a ``configure_notebook()`` antes de importar este modulo.
"""

from __future__ import annotations

import copy
import os

import comet_ml  # noqa: F401 - antes de TensorFlow
import numpy as np
import pandas as pd
import tensorflow as tf

from src.dataset.loader import get_dataset_splits, prepare_dataset
from src.dataset.provider import build_dataset_provider
from src.tracking.comet import CometTracker
from src.tracking.comet_results import CometRunIndex
from src.tracking.comet_store import CometRunStore
from src.training.evaluator import PairedBootstrap, Predictor, ThresholdSelector
from src.training.experiment import TrainingExperiment, resolve_experiment_name
from src.training.mode import resolve_resized_input_sizes
from src.training.resources import RandomSeeds
from src.training.resume import RunStore


def login_comet(config) -> None:
    CometTracker.login(config)


def set_random_seeds(config) -> None:
    RandomSeeds.set(config)


def predict_probs_and_labels(model, dataset):
    return Predictor.predict_probs_and_labels(model, dataset)


def threshold_youden_j(y_true, y_prob, *, default: float = 0.5) -> float:
    return ThresholdSelector.youden_j(y_true, y_prob, default=default)


def apply_probability_threshold(y_prob, threshold: float):
    return ThresholdSelector.apply(y_prob, threshold)


def run_training_experiment(
    config,
    mode,
    backbone_name,
    train_df,
    val_df,
    test_df,
    *,
    return_builder=False,
    return_summary=False,
    experiment_suffix=None,
    input_size=None,
    resume_store=None,
):
    return TrainingExperiment(
        config,
        mode,
        backbone_name,
        train_df,
        val_df,
        test_df,
        return_builder=return_builder,
        return_summary=return_summary,
        experiment_suffix=experiment_suffix,
        input_size=input_size,
        resume_store=resume_store,
    ).run()


def paired_auc_delta(y_true, prob_ref, prob_alt, *, groups=None, samples: int = 1000, seed: int = 42):
    return PairedBootstrap.auc_delta(y_true, prob_ref, prob_alt, groups=groups, samples=samples, seed=seed)


def experiment_name(config, mode, backbone_name, *, input_size=None, suffix=None) -> str:
    """Nombre de la corrida en Comet (incluye normalizacion si no es el default y `_seed{N}`)."""
    return resolve_experiment_name(config, mode, backbone_name, input_size=input_size, suffix=suffix)[0]


def resized_input_sizes(config, backbone_name=None):
    """Lista discreta de canvases RESIZED (enteros o pares del CONFIG)."""
    native_size = None
    if backbone_name is not None:
        from src.backbones import get_backbone

        native_size = get_backbone(backbone_name).input_size
    return resolve_resized_input_sizes(config, native_size=native_size)


__all__ = [
    "copy",
    "np",
    "os",
    "pd",
    "tf",
    "CometRunIndex",
    "CometRunStore",
    "RunStore",
    "apply_probability_threshold",
    "build_dataset_provider",
    "experiment_name",
    "get_dataset_splits",
    "login_comet",
    "paired_auc_delta",
    "predict_probs_and_labels",
    "prepare_dataset",
    "resized_input_sizes",
    "run_training_experiment",
    "set_random_seeds",
    "threshold_youden_j",
]
