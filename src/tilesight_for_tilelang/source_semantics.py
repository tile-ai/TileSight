"""Compatibility alias for model.queries.semantics."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.queries.semantics")
