"""Explicit binding of staged semantic products to the public Program API."""
from .regions import bind_regions, emit_regions, build_binding_index, RegionBinding

__all__ = ['bind_regions', 'emit_regions', 'build_binding_index', 'RegionBinding']
