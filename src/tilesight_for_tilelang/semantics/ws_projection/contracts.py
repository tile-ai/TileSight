"""Finite backend event identities; no compiler expressions or timing costs."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Instance:
    instance_id: str
    event_ref: str
    coordinate: int
    axis_ref: str | None
    kind: str  # thread_event | barrier_flip
    endpoint_ref: str | None
    source_work_ref: str | None
    work_ownership: str
    partition_kind: str


@dataclass(frozen=True)
class Edge:
    source: str
    source_event: str
    target: str
    target_event: str
    relation_refs: tuple


@dataclass(frozen=True)
class RelationAudit:
    relation_ref: str
    expected_pairs: int | None
    represented_pairs: int
    issues: tuple = ()


@dataclass(frozen=True)
class FiniteMapping:
    scope_id: str
    instances: tuple = ()
    edges: tuple = ()
    relations: tuple = ()
    initial_satisfactions: tuple = ()
    assumptions: tuple = ()
    issues: tuple = ()
    upstream_findings: tuple = ()
    upstream_readiness: str = 'not_reported'

    @property
    def projection_status(self):
        return 'partial' if self.issues or any(r.issues for r in self.relations) else 'complete'

    @property
    def upstream_status(self):
        return 'complete' if not self.upstream_findings and self.upstream_readiness=='ready_for_ws_projection' else 'partial'

    @property
    def status(self):
        return 'complete' if self.projection_status==self.upstream_status=='complete' else 'partial'
