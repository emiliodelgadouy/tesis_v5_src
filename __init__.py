"""Paquete de entrenamiento y evaluacion multirun para TesisV5."""

from pathlib import Path
from pkgutil import extend_path

# Permite que ``from src.api import *`` en los notebooks de ``pipeline/`` resuelva
# ``pipeline/src`` incluso cuando el IDE antepone la raiz del repo a PYTHONPATH.
__path__ = extend_path(__path__, __name__)
_cwd_src = str((Path.cwd() / "src").resolve())
if _cwd_src not in __path__ and Path(_cwd_src).is_dir():
    __path__.insert(0, _cwd_src)
