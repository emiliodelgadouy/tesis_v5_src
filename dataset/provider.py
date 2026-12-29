"""Pipeline tf.data para TesisV5 (PNG16 + mascara + normalizacion al vuelo, modos standard y resized)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterator, Literal

import numpy as np
import pandas as pd
import tensorflow as tf

from src.dataset.images import DEFAULT_NORMALIZATION, ImageDecoder
from src.training.mode import TrainingMode

SplitName = Literal["train", "val", "test"]


def _normalize_size(size: tuple[int, int] | int) -> tuple[int, int]:
    if isinstance(size, int):
        return (int(size), int(size))
    h, w = size
    return (int(h), int(w))


def _resize_mammo(img: tf.Tensor, target_h: int, target_w: int) -> tf.Tensor:
    """Area al reducir (evita aliasing en microcalcificaciones) y bilineal si agranda."""
    h, w = tf.shape(img)[0], tf.shape(img)[1]
    down = tf.logical_and(target_h <= h, target_w <= w)
    resized = tf.cond(
        down,
        lambda: tf.image.resize(img, [target_h, target_w], method=tf.image.ResizeMethod.AREA),
        lambda: tf.image.resize(img, [target_h, target_w], method=tf.image.ResizeMethod.BILINEAR),
    )
    resized.set_shape([target_h, target_w, 3])
    return resized


def _dataset_options(ds: tf.data.Dataset, *, deterministic: bool) -> tf.data.Dataset:
    opts = tf.data.Options()
    if hasattr(opts, "deterministic"):
        opts.deterministic = deterministic
    elif hasattr(opts, "experimental_deterministic"):
        opts.experimental_deterministic = deterministic
    return ds.with_options(opts)


@dataclass
class DatasetProviderConfig:
    image_size: tuple[int, int] | int
    batch_size: int
    seed: int = 42
    path_column: str = "path"
    mask_path_column: str = "mask_path"
    label_column: str = "cls"
    cache_dataset: bool = True
    cache_filename: str | Path | None = None
    cache_dtype: Literal["float16", "float32"] = "float16"
    normalization: str = DEFAULT_NORMALIZATION
    zscore_clip: float = 5.0
    zscore_tail: str = "soft"
    percentile_range: tuple[float, float] = (1.0, 99.9)
    use_clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    mode: str = "standard"

    def __post_init__(self) -> None:
        self.image_size = _normalize_size(self.image_size)
        self.mode = TrainingMode.parse(self.mode)
        self.percentile_range = (float(self.percentile_range[0]), float(self.percentile_range[1]))

    def with_overrides(self, **kwargs: Any) -> DatasetProviderConfig:
        return replace(self, **kwargs)


class InspectDataset:
    """Proxy sobre `tf.data.Dataset` que conserva una vista ordenada y la tabla fuente."""

    def __init__(
        self,
        dataset: tf.data.Dataset,
        *,
        name: str,
        config: DatasetProviderConfig,
        row_count: int | None = None,
        ordered_dataset: tf.data.Dataset | None = None,
        source_table: pd.DataFrame | None = None,
    ):
        self._dataset = dataset
        self._ordered_dataset = ordered_dataset or dataset
        self.name = name
        self.config = config
        self.row_count = row_count
        self.source_table = source_table

    @property
    def dataset(self) -> tf.data.Dataset:
        return self._dataset

    def ordered(self) -> tf.data.Dataset:
        return self._ordered_dataset

    def unwrap(self) -> tf.data.Dataset:
        return self._dataset

    def __iter__(self) -> Iterator:
        return iter(self._dataset)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._dataset, name)

    def __repr__(self) -> str:
        rows = f", rows={self.row_count}" if self.row_count is not None else ""
        return f"InspectDataset(name={self.name!r}{rows})"


def as_tf_dataset(dataset: tf.data.Dataset | InspectDataset) -> tf.data.Dataset:
    if isinstance(dataset, InspectDataset):
        return dataset.unwrap()
    if isinstance(dataset, DatasetSplits):
        raise TypeError("as_tf_dataset recibio DatasetSplits; pasa splits.train / .val / .test")
    return dataset


@dataclass
class DatasetSplits:
    train: InspectDataset
    val: InspectDataset
    test: InspectDataset

    def __iter__(self) -> Iterator[InspectDataset]:
        yield self.train
        yield self.val
        yield self.test

    def __getitem__(self, name: SplitName) -> InspectDataset:
        return getattr(self, name)

    def items(self) -> tuple[tuple[str, InspectDataset], ...]:
        return (("train", self.train), ("val", self.val), ("test", self.test))

    def unwrap(self) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        return self.train.unwrap(), self.val.unwrap(), self.test.unwrap()


class DatasetProvider:
    """Construye ``tf.data.Dataset`` desde tablas de TesisV5 con ``path``, ``mask_path`` y ``cls``.

    Las mamografias de TesisV5 ya estan espejadas (pared toracica a la izquierda), por lo que
    no se vuelve a aplicar flip por lateralidad.
    """

    def __init__(self, config: DatasetProviderConfig):
        self.config = config
        self._height, self._width = _normalize_size(config.image_size)
        self._out_dtype = tf.float16 if config.cache_dtype == "float16" else tf.float32

    def _process(self, path: tf.Tensor, mask_path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        cfg = self.config
        img = ImageDecoder.decode_and_normalize(
            path,
            mask_path,
            normalization=cfg.normalization,
            zscore_clip=cfg.zscore_clip,
            zscore_tail=cfg.zscore_tail,
            percentile_range=cfg.percentile_range,
        )
        if cfg.use_clahe:
            img = ImageDecoder.apply_clahe(img, cfg.clahe_clip_limit, cfg.clahe_tile_grid)
        img = _resize_mammo(img, self._height, self._width)
        return tf.cast(img, self._out_dtype), label

    def _base_dataset(self, tbl: pd.DataFrame) -> tf.data.Dataset:
        paths = tf.constant(tbl[self.config.path_column].astype(str).values)
        if self.config.mask_path_column in tbl.columns:
            mask_paths = tf.constant(tbl[self.config.mask_path_column].fillna("").astype(str).values)
        else:
            mask_paths = tf.constant([""] * len(tbl))
        labels = tf.constant(tbl[self.config.label_column].values.astype(np.float32))
        return tf.data.Dataset.from_tensor_slices((paths, mask_paths, labels))

    def build(self, tbl: pd.DataFrame, *, shuffle: bool, name: str = "dataset") -> InspectDataset:
        if len(tbl) == 0:
            raise ValueError(f"No se puede construir el dataset {name!r}: tabla vacia")
        processed = self._base_dataset(tbl).map(self._process, num_parallel_calls=tf.data.AUTOTUNE)
        if self.config.cache_filename is not None:
            cache_path = Path(self.config.cache_filename)
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            processed = processed.cache(str(cache_path))
        elif self.config.cache_dataset:
            processed = processed.cache()

        ordered_batched = _dataset_options(
            processed.batch(self.config.batch_size).prefetch(tf.data.AUTOTUNE),
            deterministic=True,
        )
        if shuffle:
            shuffled = processed.shuffle(len(tbl), seed=self.config.seed, reshuffle_each_iteration=True)
            batched = _dataset_options(
                shuffled.batch(self.config.batch_size).prefetch(tf.data.AUTOTUNE),
                deterministic=False,
            )
        else:
            batched = ordered_batched

        return InspectDataset(
            batched,
            name=name,
            config=self.config,
            row_count=len(tbl),
            ordered_dataset=ordered_batched,
            source_table=tbl,
        )

    def build_train(self, tbl: pd.DataFrame) -> InspectDataset:
        return self.build(tbl, shuffle=True, name="train")

    def build_eval(self, tbl: pd.DataFrame, *, name: str = "eval") -> InspectDataset:
        return self.build(tbl, shuffle=False, name=name)

    def build_splits(self, train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> DatasetSplits:
        return DatasetSplits(
            train=self.build_train(train),
            val=self.build_eval(val, name="val"),
            test=self.build_eval(test, name="test"),
        )


def build_dataset_provider(
    config: dict[str, Any] | None = None,
    image_size: tuple[int, int] | int | None = None,
    batch_size: int | None = None,
    *,
    provider_config: DatasetProviderConfig | None = None,
    **kwargs: Any,
) -> DatasetProvider:
    if provider_config is None:
        if image_size is None or batch_size is None:
            raise ValueError("Indica `provider_config=DatasetProviderConfig(...)` o `image_size` y `batch_size`.")
        if config is not None:
            general = config["GENERAL"]
            defaults = {
                "seed": general["RANDOM_SEED"],
                "normalization": general.get("NORMALIZATION", DEFAULT_NORMALIZATION),
                "zscore_clip": float(general.get("ZSCORE_CLIP", 5.0)),
                "zscore_tail": str(general.get("ZSCORE_TAIL", "soft")),
                "percentile_range": tuple(general.get("PERCENTILE_RANGE", (1.0, 99.9))),
                "use_clahe": bool(general.get("USE_CLAHE", False)),
            }
            kwargs = {**defaults, **kwargs}
        if "mode" in kwargs:
            kwargs["mode"] = TrainingMode.parse(kwargs["mode"])
        provider_config = DatasetProviderConfig(image_size=image_size, batch_size=batch_size, **kwargs)
    elif kwargs or config is not None:
        raise ValueError("Pasa solo `provider_config` o (config + kwargs sueltos), no ambos.")
    return DatasetProvider(provider_config)
