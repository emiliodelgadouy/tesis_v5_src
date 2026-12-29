"""Modos de entrenamiento soportados por multirun (standard y resized) y escalado de batch."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

TRAINING_MODES = ("standard", "resized")
_NORMALIZED_TO_MODE = {"standard": "standard", "simple": "standard", "resized": "resized", "full": "resized"}
_RESIZED_VARIANT_RE = re.compile(r"^resized(\d+)(?:x(\d+))?$")

REFERENCE_RESIZED_SIZE = (672, 672)
_BATCH_SIZE_CAP = 512


class TrainingMode:
    STANDARD = "standard"
    RESIZED = "resized"
    ALL = TRAINING_MODES

    def __init__(self, name: str) -> None:
        self.name = self.parse(name)

    def __str__(self) -> str:
        return self.name

    @classmethod
    def parse(cls, name: str) -> str:
        if cls.parse_resized_size(name) is not None:
            return cls.RESIZED
        key = name.strip().lower().replace("-", "").replace("_", "")
        mode = _NORMALIZED_TO_MODE.get(key)
        if mode is not None:
            return mode
        raise ValueError(f"MODE '{name}' no disponible. Opciones: {', '.join(m.upper() for m in TRAINING_MODES)} (o resized_<H>).")

    @classmethod
    def parse_resized_size(cls, name: str) -> tuple[int, int] | None:
        key = name.strip().lower().replace("-", "").replace("_", "")
        match = _RESIZED_VARIANT_RE.fullmatch(key)
        if match is None:
            return None
        height = int(match.group(1))
        width = int(match.group(2) or height)
        return (height, width)

    @classmethod
    def is_resized(cls, name: str) -> bool:
        return cls.parse(name) == cls.RESIZED


def normalize_input_size(size: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(size, int):
        value = int(size)
        if value <= 0:
            raise ValueError(f"Tamaño de entrada invalido: {size!r}")
        return (value, value)
    if isinstance(size, Sequence) and not isinstance(size, (str, bytes)) and len(size) == 2:
        height, width = int(size[0]), int(size[1])
        if height <= 0 or width <= 0:
            raise ValueError(f"Tamaño de entrada invalido: {size!r}")
        return (height, width)
    raise ValueError(f"Tamaño de entrada invalido: {size!r}. Usa un entero o (H, W).")


def resized_size_label(input_size: int | Sequence[int]) -> str:
    height, width = normalize_input_size(input_size)
    return str(height) if height == width else f"{height}x{width}"


def _coerce_size_list(raw) -> list[tuple[int, int]]:
    if isinstance(raw, (int, tuple)):
        return [normalize_input_size(raw)]
    if isinstance(raw, list):
        if not raw:
            raise ValueError("RESIZED.INPUT_SIZES esta vacio.")
        return [normalize_input_size(item) for item in raw]
    raise ValueError(f"RESIZED.INPUT_SIZES invalido: {raw!r}. Usa una lista de enteros o pares (H, W).")


def resolve_resized_input_sizes(config: Mapping, *, native_size: tuple[int, int] | None = None) -> list[tuple[int, int]]:
    resized = dict(config.get("RESIZED") or {})
    raw = resized.get("INPUT_SIZES")
    if raw is None and "INPUT_SIZE" in resized:
        raw = resized["INPUT_SIZE"]
    if raw is None:
        if native_size is None:
            raise ValueError("RESIZED.INPUT_SIZES no esta definido y no hay tamaño nativo para el default 3x.")
        nh, nw = normalize_input_size(native_size)
        return [(3 * nh, 3 * nw)]
    unique: list[tuple[int, int]] = []
    for size in _coerce_size_list(raw):
        if size not in unique:
            unique.append(size)
    if native_size is None:
        return unique
    nh, nw = normalize_input_size(native_size)
    larger = [(h, w) for h, w in unique if h > nh and w > nw]
    if not larger:
        pretty = ", ".join(resized_size_label(size) for size in unique)
        raise ValueError(f"Ningun canvas RESIZED ({pretty}) es mayor que el tamaño nativo {nh}x{nw}.")
    return larger


def resolve_resized_input_size(
    config: Mapping,
    *,
    native_size: tuple[int, int] | None = None,
    requested: int | Sequence[int] | None = None,
) -> tuple[int, int]:
    allowed = resolve_resized_input_sizes(config, native_size=native_size)
    if requested is None:
        if len(allowed) == 1:
            return allowed[0]
        pretty = ", ".join(resized_size_label(size) for size in allowed)
        raise ValueError(f"RESIZED define varios tamaños ({pretty}); pasa input_size=... o usa resized_<H>.")
    size = normalize_input_size(requested)
    if size not in allowed:
        if native_size is not None and size in resolve_resized_input_sizes(config):
            nh, nw = normalize_input_size(native_size)
            raise ValueError(f"Tamaño RESIZED {resized_size_label(size)} no es mayor que el nativo ({nh}x{nw}); usar STANDARD.")
        pretty = ", ".join(resized_size_label(item) for item in allowed)
        raise ValueError(f"Tamaño RESIZED {resized_size_label(size)} no esta en la lista discreta: {pretty}.")
    return size


def _clamp_explicit_batch(value) -> int:
    batch = int(value)
    if batch <= 0:
        raise ValueError(f"RESIZED.BATCH_SIZES invalido: {value!r}. Usa un entero >= 1.")
    return min(_BATCH_SIZE_CAP, batch)


def _lookup_resized_table(config: Mapping, table_key: str, input_size: int | Sequence[int], *, coerce):
    raw = dict(config.get("RESIZED") or {}).get(table_key)
    if raw is None:
        return None
    target = normalize_input_size(input_size)
    if isinstance(raw, Mapping):
        table = {normalize_input_size(key): coerce(value) for key, value in raw.items()}
        if target not in table:
            pretty = ", ".join(resized_size_label(key) for key in table)
            raise ValueError(f"RESIZED.{table_key} no define valor para {resized_size_label(target)}. Claves: {pretty}.")
        return table[target]
    if isinstance(raw, list):
        sizes = resolve_resized_input_sizes(config)
        if len(raw) != len(sizes):
            raise ValueError(f"RESIZED.{table_key} tiene {len(raw)} valores y INPUT_SIZES {len(sizes)}.")
        for size, value in zip(sizes, raw):
            if size == target:
                return coerce(value)
        raise ValueError(f"RESIZED.{table_key} no define valor para {resized_size_label(target)}.")
    raise ValueError(f"RESIZED.{table_key} invalido: {raw!r}.")


def resolve_resized_batch_size(config: Mapping, input_size: int | Sequence[int]) -> int | None:
    return _lookup_resized_table(config, "BATCH_SIZES", input_size, coerce=_clamp_explicit_batch)


def resolve_resized_cache(config: Mapping, input_size: int | Sequence[int]) -> bool | None:
    return _lookup_resized_table(config, "CACHE", input_size, coerce=bool)


def _floor_power_of_two(n: int) -> int:
    n = int(n)
    return 1 if n <= 1 else 1 << (n.bit_length() - 1)


def scale_batch_size(base: int, mode: str, *, input_size: tuple[int, int] | None = None, memory_scale: str = "spatial") -> int:
    mode = TrainingMode.parse(mode)
    scaled = float(base)
    if mode == TrainingMode.RESIZED and input_size is not None:
        area = max(int(input_size[0]) * int(input_size[1]), 1)
        ref_h, ref_w = REFERENCE_RESIZED_SIZE
        ratio = (ref_h * ref_w) / area
        if memory_scale == "attention":
            ratio *= ratio
        scaled = base * ratio
    return _floor_power_of_two(min(_BATCH_SIZE_CAP, max(1, int(scaled))))


def resolve_batch_size(
    config: Mapping,
    mode: str,
    backbone_name: str,
    *,
    input_size: tuple[int, int] | None = None,
) -> tuple[int, str, int]:
    mode = TrainingMode.parse(mode)
    explicit = resolve_resized_batch_size(config, input_size) if (mode == TrainingMode.RESIZED and input_size is not None) else None
    general = config["GENERAL"]
    memory_scale = "spatial"
    try:
        from src.backbones import get_backbone

        backbone = get_backbone(backbone_name)
        memory_scale = getattr(backbone, "batch_memory_scale", "spatial")
    except ValueError:
        backbone = None

    if general.get("USE_CUSTOM_BATCH_SIZE") and backbone is not None:
        custom = backbone.batch_size_for(mode)
        base, source = (custom, "backbone") if custom is not None else (int(general["BATCH_SIZE"]), "general")
    else:
        base, source = int(general["BATCH_SIZE"]), "general"

    scaled = scale_batch_size(base, mode, input_size=input_size, memory_scale=memory_scale)
    if explicit is not None:
        if source == "backbone" and scaled < explicit:
            return scaled, "backbone", int(base)
        return explicit, "resized", explicit
    return scaled, source, int(base)
