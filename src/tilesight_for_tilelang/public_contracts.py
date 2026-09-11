"""Compatibility alias for the canonical legacy result namespace."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.contracts.results.legacy")
