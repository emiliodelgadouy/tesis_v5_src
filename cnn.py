"""Keras datasets for the 09 smoke CNN: native PNG16, one binary label per image."""

from pathlib import Path

import numpy as np
import pandas as pd

from . import convert, splits

EPOCHS = 1  # one pass over native 1536 PNG16; another epoch would reread the whole pack
BATCH = 8  # 1536 x 1536 still fits on a 12 GB GPU; the pack is read from disk, not resized


def png_dataset(paths: list[str], labels: np.ndarray, side: int, batch: int, shuffle: bool, seed: int):
    """Reads native PNG16 on the fly. Nothing is resized. Keras uses channels last."""
    import tensorflow as tf

    def _load(path, label):
        png = tf.io.decode_png(tf.io.read_file(path), channels=1, dtype=tf.uint16)
        png.set_shape((side, side, 1))
        return tf.cast(png, tf.float32) / 65535.0, label

    ds = tf.data.Dataset.from_tensor_slices((list(paths), labels.astype(np.float32)))
    if shuffle:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=False)
    return ds.map(_load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE)


def png_splits(root: Path, images: pd.DataFrame, batch: int = BATCH, seed: int = splits.SEED) -> dict:
    """Train, validation and test datasets of active PNG16, plus class weights from training."""
    side = int(convert.PARAMS["side"])
    rows = images[images.split.isin(splits.ACTIVE_SPLITS)].reset_index(drop=True)
    labels = (rows.birads >= 3).astype(np.float32).to_numpy()
    paths = [str(Path(root) / rel) for rel in rows.png]
    out = {}
    for split in splits.ACTIVE_SPLITS:
        mask = rows.split.eq(split).to_numpy()
        split_paths = [paths[i] for i, keep in enumerate(mask) if keep]
        out[split] = png_dataset(split_paths, labels[mask], side, batch, shuffle=(split == "training"), seed=seed)
    train_y = labels[rows.split.eq("training").to_numpy()]
    n_pos = float(train_y.sum())
    n_neg = float(len(train_y) - n_pos)
    out["class_weight"] = {0: 1.0, 1: n_neg / max(n_pos, 1.0)}
    out["side"] = side
    out["n_training"] = int(len(train_y))
    return out
