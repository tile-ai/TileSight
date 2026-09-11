"""Compatibility alias for report.terminal."""
from importlib import import_module
import sys
sys.modules[__name__] = import_module("tilesight_for_tilelang.report.terminal")
