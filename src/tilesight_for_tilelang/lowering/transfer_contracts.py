"""Compatibility alias for model.lowering.transfer_contracts."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.lowering.transfer_contracts")
