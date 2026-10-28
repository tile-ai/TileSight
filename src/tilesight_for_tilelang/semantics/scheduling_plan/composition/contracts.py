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


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    kind: str
    source_event: str = 'done'
    target_event: str = 'start'
    distance: int = 0
    conservative: bool = False
    reason: str = ''
    basis: str = 'source_requirement'


@dataclass(frozen=True)
class Effect:
    endpoint: str
    region: object
    mode: str
    definite: bool = True
    domain: tuple = ()
    access_ref: str = ''


@dataclass(frozen=True)
class Boundary:
    incoming_reads: tuple = ()
    outgoing_writes: tuple = ()
    outstanding_reads: tuple = ()
    overwrites: tuple = ()
    issue_first: tuple = ()
    issue_last: tuple = ()
    pending_protocols: tuple = ()
    # Uninterpreted effects cannot be converted into invented reads/writes.
    unknown_effects: tuple = ()


@dataclass(frozen=True, eq=False)
class OperationInput:
    instance: object = field(repr=False)
    operation: object = field(repr=False)
    domain: object = None
    reads: tuple = ()
    writes: tuple = ()
    active: bool = True
    assumptions: tuple = ()
    diagnostics: tuple = ()

    @property
    def endpoint_id(self):
        return self.instance.instance_id


@dataclass(frozen=True, eq=False)
class SegmentFacts:
    operations: tuple[OperationInput, ...]
    equal_symbols: tuple = ()
    scalar_relations: tuple = ()
    diagnostics: tuple = ()


@dataclass(frozen=True)
class SegmentResult:
    segment_id: str
    instance_ids: tuple
    boundary: Boundary
    relations: tuple = ()
    diagnostics: tuple = ()
    assumptions: tuple = ()
    protocols: tuple = ()


@dataclass(frozen=True)
class RegionSummary:
    region_id: str
    kind: str
    boundary: Boundary
    children: tuple = ()
    relations: tuple = ()
    diagnostics: tuple = ()
    assumptions: tuple = ()
    projections: tuple = ()
    loop_domain: object = None
    inherited: object = None
    loop_completion: object = None


@dataclass(frozen=True, eq=False)
class CompositionResult:
    layout: RegionLayout = field(repr=False)
    root: RegionSummary
    segments: tuple[SegmentResult, ...] = ()
    consumed_instances: tuple = ()
    diagnostics: tuple = ()
