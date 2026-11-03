"""Immutable products for WS P2 to common PipelinePlan conversion."""
from dataclasses import dataclass


@dataclass(frozen=True)
class EventDisposition:
    event_ref: str
    operation_ref: str | None
    region: str | None
    disposition: str
    domains: tuple = ()
    source_work_ref: str | None = None
    issues: tuple = ()


@dataclass(frozen=True)
class OperationTemplateProjection:
    operations: tuple = ()
    dispositions: tuple[EventDisposition, ...] = ()
    control_projection: tuple = ()
    inventory: tuple = ()
    requirements: tuple = ()
    audit: tuple = ()

    @property
    def status(self):
        return 'complete' if not self.requirements else 'partial'


@dataclass(frozen=True)
class WorkAllocation:
    operation_ref: str
    event_refs: tuple
    source_work_refs: tuple
    region: str
    quantities: tuple
    issues: tuple = ()


@dataclass(frozen=True)
class SourceWorkAllocation:
    endpoint_ref: str
    source_work_ref: str | None
    event_refs: tuple
    operation_shares: tuple
    source_quantities: tuple
    allocated_quantities: tuple
    discarded_quantities: tuple = ()
    disposition: str = 'allocated'
    participant_partition_error: tuple | None = None
    issues: tuple = ()


@dataclass(frozen=True)
class TemplateWorkProjection:
    operations: tuple = ()
    allocations: tuple[WorkAllocation, ...] = ()
    sources: tuple[SourceWorkAllocation, ...] = ()
    requirements: tuple = ()
    audit: tuple = ()

    @property
    def status(self):
        return 'complete' if not self.requirements else 'partial'


@dataclass(frozen=True)
class RelationDisposition:
    relation_ref: str
    disposition: str
    source: str | None = None
    target: str | None = None
    dependency: object = None
    source_domain: object = None
    target_domain: object = None
    issues: tuple = ()


@dataclass(frozen=True)
class TemplateRelationProjection:
    operations: tuple = ()
    dispositions: tuple[EventDisposition, ...] = ()
    dependencies: tuple = ()
    relations: tuple[RelationDisposition, ...] = ()
    requirements: tuple = ()
    audit: tuple = ()

    @property
    def status(self):
        return 'complete' if not self.requirements else 'partial'


@dataclass(frozen=True)
class PipelinePlanAssembly:
    pipeline: object = None
    prologue: object = None
    epilogue: object = None
    operations: tuple = ()
    serial_projection: tuple = ()
    requirements: tuple = ()
    audit: tuple = ()

    @property
    def status(self):
        return 'complete' if not self.requirements else 'partial'


@dataclass(frozen=True)
class WSConversionProducts:
    templates: OperationTemplateProjection
    work: TemplateWorkProjection
    relations: TemplateRelationProjection
    assembly: PipelinePlanAssembly

    @property
    def requirements(self):
        return tuple(dict.fromkeys((*self.templates.requirements, *self.work.requirements,
                                    *self.relations.requirements, *self.assembly.requirements)))

    @property
    def status(self):
        return 'complete' if not self.requirements else 'partial'
