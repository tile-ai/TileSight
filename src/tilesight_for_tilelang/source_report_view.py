"""Compatibility alias for report.adapters.source."""
from importlib import import_module
import sys
sys.modules[__name__] = import_module("tilesight_for_tilelang.report.adapters.source")
