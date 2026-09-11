"""Compatibility module alias for strict serialization and its globals."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.codec")
