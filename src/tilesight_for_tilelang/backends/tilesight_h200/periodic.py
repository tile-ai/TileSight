"""Compatibility alias for model.backends.tilesight.periodic."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.backends.tilesight.periodic")
