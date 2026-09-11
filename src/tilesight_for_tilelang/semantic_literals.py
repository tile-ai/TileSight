"""Compatibility alias; implementation is maintained in model.semantics.literals."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("tilesight_for_tilelang.model.semantics.literals")
