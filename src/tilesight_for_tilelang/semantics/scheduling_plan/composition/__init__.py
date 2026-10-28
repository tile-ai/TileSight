"""P3 region composition; Part A is independently inspectable."""
from .contracts import RegionLayout, RegionNode, SegmentInput
from .layout import partition_regions
from .reporting import region_layout_report, region_segments_report, region_composition_report
from .segments import analyze_segments
from .compose import assemble_regions
from .segment_analysis import analyze_segment
from .reduction import reduce_regions, validate_reduction
from .reduction_reporting import reduction_report

__all__ = ['RegionLayout', 'RegionNode', 'SegmentInput', 'partition_regions', 'region_layout_report',
           'analyze_segments', 'region_segments_report', 'assemble_regions', 'region_composition_report',
           'reduce_regions', 'validate_reduction', 'reduction_report']
