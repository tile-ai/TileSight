"""Compatibility alias for model.lowering.direct_access_cost."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.lowering.direct_access_cost")
