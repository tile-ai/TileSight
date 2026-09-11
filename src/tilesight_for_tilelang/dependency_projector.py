"""Compatibility alias for model.graph.dependency_projector."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.graph.dependency_projector")
