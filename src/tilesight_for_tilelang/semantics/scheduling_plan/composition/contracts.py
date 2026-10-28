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
class OperationEndpoint:
    instance_id: str
    source_operation_id: str
    source: str
    expression_path: tuple
    issuer_ref: str | None
    participants: object
    active: bool
    workload_ref: str
    bindings: tuple = ()
    cost_weight: tuple | None = (1, 1)
    aggregation_ref: str | None = None


@dataclass(frozen=True)
class SegmentResult:
    unit_id: str
    kind: str
    instance_ids: tuple
    operations: tuple[OperationEndpoint, ...] = ()
    dependencies: tuple = ()
    diagnostics: tuple = ()
    assumptions: tuple = ()
    provenance: tuple = ()
    unknown_operations: tuple = ()
    placement: str = 'segment_body'


@dataclass(frozen=True, eq=False)
class SegmentAnalysis:
    layout: RegionLayout = field(repr=False)
    segments: object  # immutable mapping: segment_id -> SegmentResult
    evaluations: object  # immutable mapping: owner region -> SegmentResult
    consumed_instances: tuple = ()
    external_value_references: tuple = ()
    diagnostics: tuple = ()

    @property
    def input_identity(self):
        return self.layout.input_identity


@dataclass(frozen=True)
class AssembledRegion:
    region_id: str
    kind: str
    children: tuple = ()
    segment_ref: str | None = None
    p2_ref: str | None = None
    evaluation_ref: str | None = None
    evaluation_position: str | None = None
    ordering: str = 'preserved'
    source_kind: str = ''
    diagnostics: tuple = ()
    loop_domain: object = None
    inherited: object = None
    loop_completion: object = None


@dataclass(frozen=True, eq=False)
class CompositionResult:
    layout: RegionLayout = field(repr=False)
    analysis: SegmentAnalysis = field(repr=False)
    root: AssembledRegion
    diagnostics: tuple = ()
