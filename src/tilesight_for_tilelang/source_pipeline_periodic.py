"""Compatibility alias for model.graph.periodic_pipeline."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.graph.periodic_pipeline")
