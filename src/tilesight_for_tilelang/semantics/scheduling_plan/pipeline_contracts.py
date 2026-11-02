"""P2 products keyed by P1 target instances, independent of workload/timing."""
from dataclasses import dataclass, field

from .contracts import ExecutionStructure, ExecutionNode, OperationInstance, PlannedOperation


@dataclass(frozen=True)
class PipelineEndpoint:
    """One retained target instance and its immutable source facts.

    A semantic site is not yet a backend Phase. Tuple order is inventory order,
    never an implicit actor sequence. Concrete
    inner bindings and cost weights remain separate facts owned by P1.
    """
    instance: OperationInstance
    operation: PlannedOperation = field(repr=False, compare=False)

    @property
    def endpoint_id(self):
        return self.instance.instance_id


@dataclass(frozen=True, eq=False)
class PipelineRelations:
    node: ExecutionNode = field(repr=False, compare=False)
    endpoints: tuple[PipelineEndpoint, ...] = ()
    deferred_instances: tuple[OperationInstance, ...] = ()
    deferred_regions: tuple[ExecutionNode, ...] = field(default=(), repr=False, compare=False)
    inherited_diagnostics: tuple = ()
    # Distinguish unexecuted internal inference from an empty successful result.
    relation_status: str = 'not_run'
    same_round: object = field(default=None, repr=False, compare=False)
    cross_round: object = field(default=None, repr=False, compare=False)
    origin: str = 'explicit_pipelined'
    header_instances: tuple[OperationInstance, ...] = ()

    @property
    def scope_id(self):
        return self.node.node_id


@dataclass(frozen=True)
class ScopeBinding:
    """P2 execution ownership, independent of P1's annotation-only scope IDs."""
    scope_id: str
    origin: str
    body_instance_ids: tuple[str, ...]
    header_instance_ids: tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class PipelineAnalysis:
    execution: ExecutionStructure = field(repr=False, compare=False)
    plans: tuple[PipelineRelations, ...] = ()
    deferred_scopes: tuple = ()
    outside_instances: tuple[OperationInstance, ...] = ()
    scope_bindings: tuple[ScopeBinding, ...] = ()
    ws_plans: tuple = ()

    @property
    def input_identity(self):
        return self.execution.input_identity
