"""Compatibility module; definitions live at contracts.codec.serialization."""
from importlib import import_module as _import_module
import sys as _sys
_sys.modules[__name__] = _import_module("tilesight_for_tilelang.contracts.codec.serialization")
