"""Unified TileSight interface for TileLang-style tile programs.

Recommended usage::

    from tilesight.tilesight_new_api import program as sight

    result = sight.analyze(program, arch, options=sight.Options(ii_mode="resource_ii", cache="fast"))
    op = result.op("main/kv/load_K")
    print(op.count, op.traffic_total.ddr_read_bytes)
"""

from .analysis import UnsupportedError, analyze
from .builder import BufferRef, KernelBuilder, TensorRef, TensorSlice, sequential_program, tiles
from .contract import (
    BlockMapper, CutlassSm90, ExplicitOrder, LinearBlockId, PanelSwizzle, register_block_mapper,
    Actor, Buffer, BufferSlots, Carry, Compute, ContractError, Dependency, EventRef,
    FromWorkGroup, Launch, LaunchEdge, Load, Loop, Persistent, Pipeline, Program,
    Projection, ResourceOrder, Sequence, Store, Sync, TileAccess, UnitPipeline, WorkAxis, WorkGroup,
    WorkRun, WorkUnits, done, start,
)
from .options import Context, LatencyEntry, LatencyTable, Options, TrafficAssumption
from .latency_model import (A100_CPASYNC_LATENCY, AsyncLatencyModel, B200_LATENCY, B6000_CPASYNC_LATENCY, B6000_TMA_LATENCY,
                            H200_SXM_LATENCY, LOAD_PROTOCOLS, MI210_CK_LATENCY, latency_profile, tensor_issue)
from .results import (
    AnalysisResult, CacheAccessReport, CacheReport, CompletionInterval, CostGroup,
    CostGroupKey, Diagnostics, IIComponents, LaunchResult, OpResult, ProgramResult,
    RegionGroupResult, RegionResult, ServiceInterval, TrafficInterval,
    WorkGroupSummary,
)
from .snapshot import program_from_snapshot, program_to_snapshot
from .traffic import Traffic, TrafficShare
from .validation import (
    IDENTITY_FIELDS, Measurement, ValidationCase, ValidationReport, load_baseline_predictions, load_measurements,
    parse_shape_id, validate,
)
from .compare import ComparisonResult, Observation, compare
from .op_report import format_op_table, op_metrics, op_table, select_ops
from .perfetto import export_perfetto, perfetto_trace

__all__ = [
    "BufferRef", "KernelBuilder", "Measurement", "TensorRef", "TensorSlice", "ValidationCase", "ValidationReport",
    "BlockMapper", "CutlassSm90", "ExplicitOrder", "LinearBlockId", "PanelSwizzle", "register_block_mapper",
    "IDENTITY_FIELDS", "load_baseline_predictions", "load_measurements", "parse_shape_id", "sequential_program", "tiles", "validate",
    "A100_CPASYNC_LATENCY", "AsyncLatencyModel", "B200_LATENCY", "B6000_CPASYNC_LATENCY", "B6000_TMA_LATENCY",
    "H200_SXM_LATENCY", "LOAD_PROTOCOLS", "MI210_CK_LATENCY", "latency_profile", "tensor_issue",
    "Actor", "AnalysisResult", "Buffer", "BufferSlots", "CacheAccessReport", "CacheReport",
    "Carry", "ComparisonResult", "CompletionInterval", "Compute", "Context",
    "ContractError", "CostGroup", "CostGroupKey", "Dependency", "Diagnostics", "EventRef",
    "FromWorkGroup", "IIComponents", "LatencyEntry", "LatencyTable", "Launch",
    "LaunchEdge", "LaunchResult", "Load", "Loop", "Observation", "OpResult", "Options",
    "Persistent", "Pipeline", "Program", "ProgramResult", "Projection",
    "RegionGroupResult", "RegionResult", "ResourceOrder", "Sequence", "ServiceInterval",
    "Store", "Sync", "TileAccess", "Traffic", "TrafficAssumption", "TrafficInterval", "TrafficShare",
    "UnitPipeline", "UnsupportedError", "WorkAxis", "WorkGroup", "WorkGroupSummary", "WorkRun",
    "WorkUnits", "analyze", "compare", "done", "export_perfetto", "format_op_table", "op_metrics", "op_table",
    "perfetto_trace", "select_ops",
    "program_from_snapshot", "program_to_snapshot", "start",
]
