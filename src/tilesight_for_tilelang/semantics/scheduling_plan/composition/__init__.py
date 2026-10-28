"""P3 region composition; Part A is independently inspectable."""
from .contracts import RegionLayout, RegionNode, SegmentInput
from .layout import partition_regions
from .reporting import region_layout_report

__all__ = ['RegionLayout', 'RegionNode', 'SegmentInput', 'partition_regions', 'region_layout_report']
