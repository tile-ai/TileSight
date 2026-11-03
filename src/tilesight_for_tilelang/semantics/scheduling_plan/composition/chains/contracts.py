"""P3-B chain products. Loop bodies remain references to A/P2 products."""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Endpoint:
    instance: object
    operation: object

    @property
    def endpoint_id(self):
        return self.instance.instance_id


@dataclass(frozen=True)
class ChainResult:
    chain_id: str
    item_ids: tuple
    instance_ids: tuple
    boundary_ids: tuple
    dependencies: tuple = ()
    diagnostics: tuple = ()


@dataclass(frozen=True)
class Boundary:
    endpoint_id: str
    chain_id: str
    item_id: str
    loop_ref: str
    incoming: tuple
    protocol_entry: str
    pipeline_boundary: object = None
    protocol_exit: str = 'drained_by_P3_boundary'
    assumption: str = 'P3 hard separator, including zero-trip loops; not an emitted hardware barrier'


@dataclass(frozen=True)
class ChainAnalysis:
    layout: object = field(repr=False)
    chains: object
    operations: tuple
    boundaries: object
    groups: object
    dependencies: tuple
    consumed_instances: tuple
    diagnostics: tuple = ()
    assumptions: tuple = ()
    source_findings: tuple = ()
    protocols: tuple = ()
    collectives: tuple = ()
    scalar_references: tuple = ()
    completion_frontiers: object = None
    synchronizations: tuple = ()

    @property
    def input_identity(self):
        return self.layout.input_identity
