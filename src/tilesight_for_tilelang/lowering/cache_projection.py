"""Compatibility alias for model.lowering.cache_projection."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.lowering.cache_projection")
