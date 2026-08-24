"""Versioned adapter-owned data contracts.

No type in this module stores a TileLang builder object or a TileSight model
object. That separation is the core maintenance boundary of the project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal


SCHEMA_VERSION = "0.1"


class ProfileStatus(str, Enum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


@dataclass(frozen=True)
class Diagnostic:
    code: str
    severity: Literal["info", "warning", "error"]
    message: str
    source_path: str | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Provenance:
    tilelang_version: str
    tilelang_commit: str | None
    target_arch: str
    checkpoint: str
    specialization: dict[str, Any]
    structural_hash: str
    source_ref: str | None = None


@dataclass(frozen=True)
class IRComponentOccurrence:
    source_path: str
    node_type: str
    op_name: str | None
    field_summary: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CensusReport:
    schema_version: str
    node_type_counts: dict[str, int]
    call_op_counts: dict[str, int]
    annotation_key_counts: dict[str, int]
    memory_scope_counts: dict[str, int]
    occurrences: tuple[IRComponentOccurrence, ...]


@dataclass(frozen=True)
class IRSnapshot:
    prim_func: Any = field(repr=False, compare=False)
    entry_name: str = "main"
    provenance: Provenance | None = None
    script: str = ""


@dataclass(frozen=True)
class BufferPlan:
    id: str
    name: str
    shape: tuple[int | str, ...]
    dtype: str
    scope: str
    role: Literal["input", "output", "workspace", "unknown"]


@dataclass(frozen=True)
class LaunchPlan:
    grid: tuple[int | str, int | str, int | str]
    block: tuple[int | str, int | str, int | str]
    cluster: tuple[int | str, int | str, int | str] | None = None


@dataclass(frozen=True)
class LoopPlan:
    id: str
    parent_id: str | None
    kind: str
    extent: int | str
    thread_tag: str | None
    annotations: dict[str, Any]


@dataclass(frozen=True)
class RegionPlan:
    buffer_id: str
    ranges: tuple[tuple[int | str, int | str], ...]


@dataclass(frozen=True)
class FillOp:
    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    destination: RegionPlan
    value: int | float | str
    kind: str = field(default="fill", init=False)


@dataclass(frozen=True)
class CopyOp:
    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    source: RegionPlan
    destination: RegionPlan
    annotations: dict[str, Any]
    kind: str = field(default="copy", init=False)


@dataclass(frozen=True)
class MatmulOp:
    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    lhs: RegionPlan
    rhs: RegionPlan
    accumulator: RegionPlan
    m: int
    n: int
    k: int
    tile_m: int
    tile_n: int
    tile_k: int
    warp_m: int
    warp_n: int
    warp_k: int
    transpose_a: bool
    transpose_b: bool
    stage_num: int
    mma_type: str
    kind: str = field(default="matmul", init=False)


@dataclass(frozen=True)
class OpaqueOp:
    id: str
    source_path: str
    loop_ids: tuple[str, ...]
    original_op_name: str
    raw_summary: dict[str, Any]
    side_effects_known: bool = False
    kind: str = field(default="opaque", init=False)


OperationPlan = FillOp | CopyOp | MatmulOp | OpaqueOp


@dataclass(frozen=True)
class DependencyEdge:
    source_op_id: str
    destination_op_id: str
    reason: Literal["raw", "war", "waw", "control", "opaque_barrier"]
    buffer_id: str | None = None


@dataclass(frozen=True)
class CoverageReport:
    total_components: int
    decoded_components: int
    opaque_components: int
    unsupported_components: int
    unknown_op_names: tuple[str, ...]
    unconsumed_annotations: tuple[str, ...]
    semantic_complete: bool
    dependency_complete: bool


@dataclass(frozen=True)
class KernelPlan:
    schema_version: str
    kernel_id: str
    provenance: Provenance
    launch: LaunchPlan
    buffers: tuple[BufferPlan, ...]
    loops: tuple[LoopPlan, ...]
    operations: tuple[OperationPlan, ...]
    dependencies: tuple[DependencyEdge, ...]
    schedule_attributes: dict[str, Any]
    coverage: CoverageReport
    diagnostics: tuple[Diagnostic, ...]


@dataclass(frozen=True)
class GemmModelInput:
    op_shape: tuple[int, int, int]
    tb_shape: tuple[int, int, int]
    wp_shape: tuple[int, int, int]
    stage_num: int
    mem_levels: dict[str, list[int | float]]
    mma_type: str
    batch: int = 1
    row_panel: int = 1
    column_panel: int | None = None
    raster_axis: str = "legacy"


@dataclass(frozen=True)
class ProfileOutcome:
    schema_version: str
    status: ProfileStatus
    kernel_id: str
    model_id: str | None
    model_input: dict[str, Any] | None
    metrics: dict[str, Any] | None
    coverage: CoverageReport
    diagnostics: tuple[Diagnostic, ...]
    provenance: dict[str, Any]
