"""Decodificacion de PNG16 + mascara mamaria y normalizacion al vuelo en TensorFlow puro.

Las imagenes de TesisV5 son PNG uint16 de 1 canal (fondo exactamente 0, tejido >= 1,
pared toracica ya a la izquierda) acompañadas de una mascara binaria 0/255.
La salida es RGB float32 en [0.0, 255.0] (fondo 0.0, tejido continuo en [1.0, 255.0]),
preservando precision de 16 bits sin cuantizar a uint8 y siendo compatible con
``preprocess_input`` de todos los backbones y con ``RandomBrightness(value_range=(0, 255))``.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

NORMALIZATION_MODES = ("zscore_robust", "zscore", "percentile", "original")
DEFAULT_NORMALIZATION = "zscore_robust"
ZSCORE_TAILS = ("soft", "clip")
IQR_TO_STD = 1.349  # igual que pipeline/src/intensity.py
_SOFT_MARGIN = 0.05  # fraccion de [0, 1] reservada para cada cola suave


def _tissue_quantiles_u16(tissue_i32: tf.Tensor, probs: tuple[float, ...]) -> tf.Tensor:
    """Percentiles exactos (inverted_cdf) sobre enteros 0..65535 mediante histograma O(N)."""
    hist = tf.math.bincount(
        tf.clip_by_value(tissue_i32, 0, 65535),
        minlength=65536,
        maxlength=65536,
        dtype=tf.int32,
    )
    cdf = tf.cumsum(hist)
    n = tf.cast(tf.maximum(cdf[-1], 1), tf.float64)
    targets = tf.cast(tf.math.ceil(tf.constant(probs, dtype=tf.float64) * n), tf.int32)
    return tf.cast(tf.searchsorted(cdf, targets, side="left"), tf.float32)


def _z_to_unit_interval(z: tf.Tensor, z_clip: float, tail: str) -> tf.Tensor:
    """Mapea z a [0, 1]: lineal en [-z_clip, z_clip]; colas duras ('clip') o C1 suaves ('soft')."""
    c = tf.constant(float(z_clip), dtype=tf.float32)
    if tail == "clip":
        return (tf.clip_by_value(z, -c, c) + c) / (2.0 * c)
    if tail == "soft":
        # Lineal en [-c, c] -> [m, 1 - m] con pendiente k = (1 - 2m) / (2c).
        # Fuera de [-c, c], cola racional m * u / (1 + u) con u = (k / m) * d:
        # C1 continua (misma pendiente k en +/-c), estrictamente monotona y sin
        # saturacion exponencial (conserva orden entre microcalcificaciones muy brillantes).
        m = tf.constant(_SOFT_MARGIN, dtype=tf.float32)
        slope_over_m = (1.0 - 2.0 * m) / (2.0 * c * m)
        linear = m + (1.0 - 2.0 * m) * (z + c) / (2.0 * c)
        u_hi = slope_over_m * tf.maximum(z - c, 0.0)
        u_lo = slope_over_m * tf.maximum(-c - z, 0.0)
        hi = 1.0 - m + m * (u_hi / (1.0 + u_hi))
        lo = m - m * (u_lo / (1.0 + u_lo))
        return tf.where(z > c, hi, tf.where(z < -c, lo, linear))
    raise ValueError(f"zscore_tail desconocido: {tail!r}; usar {ZSCORE_TAILS}")


def normalize_png16(
    img_u16: tf.Tensor,
    mask: tf.Tensor,
    *,
    mode: str = DEFAULT_NORMALIZATION,
    zscore_clip: float = 5.0,
    zscore_tail: str = "soft",
    percentile_range: tuple[float, float] = (1.0, 99.9),
) -> tf.Tensor:
    """Normaliza un tensor (H, W, 1) uint16 dentro de ``mask`` (bool) -> (H, W, 3) float32 en [0, 255]."""
    if mode not in NORMALIZATION_MODES:
        raise ValueError(f"NORMALIZATION desconocida: {mode!r}; usar {NORMALIZATION_MODES}")

    img_f = tf.cast(img_u16, tf.float32)
    mask_b = tf.cast(mask, tf.bool)
    has_tissue = tf.reduce_any(mask_b)
    tissue_i32 = tf.boolean_mask(tf.cast(img_u16, tf.int32), mask_b)
    tissue_f = tf.cast(tissue_i32, tf.float32)

    if mode == "zscore_robust":
        q = _tissue_quantiles_u16(tissue_i32, (0.25, 0.50, 0.75))
        center = q[1]
        iqr_scale = (q[2] - q[0]) / tf.constant(IQR_TO_STD, dtype=tf.float32)
        std_fallback = tf.math.reduce_std(tissue_f)
        scale = tf.where(iqr_scale > 0.0, iqr_scale, tf.maximum(std_fallback, 1.0))
        z = (img_f - center) / scale
        y = _z_to_unit_interval(z, zscore_clip, zscore_tail)
    elif mode == "zscore":
        center = tf.reduce_mean(tissue_f)
        scale = tf.maximum(tf.math.reduce_std(tissue_f), 1.0)
        z = (img_f - center) / scale
        y = _z_to_unit_interval(z, zscore_clip, zscore_tail)
    elif mode == "percentile":
        p_lo, p_hi = float(percentile_range[0]) / 100.0, float(percentile_range[1]) / 100.0
        q = _tissue_quantiles_u16(tissue_i32, (p_lo, p_hi))
        lo, hi = q[0], q[1]
        span = tf.maximum(hi - lo, 1.0)
        y = tf.clip_by_value((img_f - lo) / span, 0.0, 1.0)
    else:  # "original": escala lineal a [0, 255] dividida por p99.9 del tejido
        p999 = _tissue_quantiles_u16(tissue_i32, (0.999,))[0]
        y = tf.clip_by_value(img_f / tf.maximum(p999, 1.0), 0.0, 1.0)

    out_1ch = tf.where(has_tissue & mask_b, 1.0 + 254.0 * y, 0.0)
    out_3ch = tf.image.grayscale_to_rgb(out_1ch)
    out_3ch.set_shape([None, None, 3])
    return out_3ch


def _clahe_np_uint8(image: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    import cv2

    arr = np.asarray(image)
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY) if arr.ndim == 3 and arr.shape[-1] == 3 else arr.astype(np.uint8).reshape(arr.shape[0], arr.shape[1])
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile_grid), int(tile_grid)))
    eq = clahe.apply(gray)
    return np.repeat(eq[..., None], 3, axis=-1).astype(np.float32)


class ImageDecoder:
    """Decodifica PNG16 + mascara de TesisV5 y aplica normalizacion mamaria al vuelo."""

    @staticmethod
    def decode_png16(path: tf.Tensor) -> tf.Tensor:
        raw = tf.io.read_file(path)
        img = tf.image.decode_png(raw, channels=1, dtype=tf.uint16)
        img.set_shape([None, None, 1])
        return img

    @staticmethod
    def decode_mask(mask_path: tf.Tensor, img_u16: tf.Tensor) -> tf.Tensor:
        has_path = tf.strings.length(mask_path) > 0

        def _read_mask() -> tf.Tensor:
            m = tf.image.decode_png(tf.io.read_file(mask_path), channels=1, dtype=tf.uint8)
            m.set_shape([None, None, 1])
            return m > 0

        mask = tf.cond(has_path, _read_mask, lambda: img_u16 > 0)
        mask.set_shape([None, None, 1])
        return mask

    @classmethod
    def decode_and_normalize(
        cls,
        path: tf.Tensor,
        mask_path: tf.Tensor,
        *,
        normalization: str = DEFAULT_NORMALIZATION,
        zscore_clip: float = 5.0,
        zscore_tail: str = "soft",
        percentile_range: tuple[float, float] = (1.0, 99.9),
    ) -> tf.Tensor:
        img_u16 = cls.decode_png16(path)
        mask = cls.decode_mask(mask_path, img_u16)
        return normalize_png16(
            img_u16,
            mask,
            mode=normalization,
            zscore_clip=zscore_clip,
            zscore_tail=zscore_tail,
            percentile_range=percentile_range,
        )

    @staticmethod
    def apply_clahe(img: tf.Tensor, clip_limit: float = 2.0, tile_grid: int = 8) -> tf.Tensor:
        """CLAHE opcional sobre luminancia; salida RGB float32 en [0, 255]."""
        img_u8 = tf.cast(tf.clip_by_value(tf.cast(img, tf.float32), 0.0, 255.0), tf.uint8)
        out = tf.numpy_function(func=lambda x: _clahe_np_uint8(x, clip_limit, tile_grid), inp=[img_u8], Tout=tf.float32)
        out.set_shape([None, None, 3])
        return out
