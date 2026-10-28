"""P3 structural products. References preserve upstream facts, not copied solvers."""
from dataclasses import dataclass, field

from ..contracts import ExecutionNode
from ..pipeline_contracts import PipelineAnalysis


@dataclass(frozen=True, eq=False)
class RegionNode:
    region_id: str
    kind: str
    source_node: ExecutionNode = field(repr=False)
    children: tuple = ()  # (upstream role, RegionNode); order is not implied for groups
    local_instance_ids: tuple[str, ...] = ()
    scope_id: str | None = None
    segment_id: str | None = None


@dataclass(frozen=True, eq=False)
class SegmentInput:
    segment_id: str
    parent_region_id: str | None
    body: tuple = ()  # (upstream role, exact loop-free ExecutionNode)
    instance_ids: tuple[str, ...] = ()
    enclosing_loop_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class InstanceOwnership:
    instance_id: str
    owner_id: str
    placement: str
    disposition: str


@dataclass(frozen=True, eq=False)
class RegionLayout:
    pipeline_analysis: PipelineAnalysis = field(repr=False)
    root: RegionNode
    segments: tuple[SegmentInput, ...] = ()
    ownership: tuple[InstanceOwnership, ...] = ()
    diagnostics: tuple = ()

    @property
    def input_identity(self):
        return self.pipeline_analysis.input_identity
