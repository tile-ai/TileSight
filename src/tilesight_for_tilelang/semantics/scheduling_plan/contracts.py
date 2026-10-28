"""Immutable products of target-structure normalization."""
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class PlanDiagnostic:
    code: str
    node_id: str
    source: str
    explanation: str


@dataclass(frozen=True)
class ExecutionNode:
    node_id: str
    kind: str
    source: str
    occurrence: tuple
    children: tuple = ()  # (source child role, ExecutionNode)
    operations: tuple = ()  # Target instance IDs; NOT a serial expression schedule.
    reason: str = ''
    stages: int | None = None
    original: Any = field(default=None, repr=False, compare=False)
    pipeline_id: str | None = None
    segment_id: str | None = None
    effective_domain: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class PlannedOperation:
    operation_id: str
    owner: str
    disposition: str  # retained | deferred | inactive
    site: Any = field(repr=False, compare=False)
    context: Any = field(repr=False, compare=False)
    issuer: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class ExecutionStructure:
    input_identity: str
    selected: Any = field(repr=False, compare=False)
    root: ExecutionNode
    operations: tuple
    source_mapping: tuple  # (source, occurrence, target owner, disposition)
    diagnostics: tuple = ()
    instances: tuple = ()
    expansions: tuple = ()
    pipeline_scopes: tuple = ()
    inner_loop_mode: str = 'cap16'
    segments: tuple = ()
    parameter_domains: tuple = ()
    slot_regions: tuple = ()
    multiplicity_plans: tuple = ()
    representative_cta: Any = None
    conditional_values: tuple = ()
    ws_scopes: tuple = ()

    @property
    def coverage_status(self):
        return 'limited' if (self.diagnostics or self.selected.coverage_status != 'complete') else 'complete'


@dataclass(frozen=True)
class IterationBinding:
    source_loop: str
    occurrence: tuple
    variable: Any = field(repr=False, compare=False)
    minimum: int
    extent: int
    representative_index: int
    representative_count: int
    actual_value: int | None


@dataclass(frozen=True)
class OperationInstance:
    instance_id: str
    source_operation_id: str
    owner: str
    pipeline_id: str | None
    bindings: tuple = ()
    cost_weight: tuple | None = (1, 1)
    disposition: str = 'retained'
    segment_id: str | None = None
    aggregation_ref: str | None = None
    participants: Any = None


@dataclass(frozen=True)
class LoopExpansion:
    target_node: str
    source: str
    pipeline_id: str
    minimum: int | None
    extent: int | None
    representatives: int | None
    mode: str
    status: str


@dataclass(frozen=True)
class PipelineScope:
    node_id: str
    source: str
    status: str
    projection_readiness: str = 'not_analyzed'


@dataclass(frozen=True)
class RepresentativeCta:
    status: str  # chosen | not_applicable | unresolved | empty
    reason: str = ''
    grid: tuple = ()
    coordinates: tuple = ()
    linear_id: int | None = None
    coordinate_bindings: tuple = ()  # stable query symbol ID -> integer
    conditions: tuple = ()
    may_vary_by_cta: bool = False
    evaluations: int = 0
    evaluation_limit: int = 200_000
    policy: str = 'first_feasible_arm_then_smallest_linear_cta_x_fastest'
