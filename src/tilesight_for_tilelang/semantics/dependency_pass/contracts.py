"""Dependency-stage facts; independent of workload and target scheduling IR."""
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

from ..contracts import AccessDescription, ContextNode, OperationSite, StructureQueryLog, StructureResult


@dataclass(frozen=True, eq=False)
class AccessField:
    """A query result, not a proof of address validity or rectangular geometry."""
    original: Any = field(repr=False)
    value: Any = field(repr=False)
    status: str
    query_ref: Optional[str] = None
    reasons: Tuple[str, ...] = ()


@dataclass(frozen=True, eq=False)
class ProjectedAccess:
    endpoint_id: str
    access_ref: str
    description: AccessDescription = field(repr=False)
    offsets: Tuple[AccessField, ...] = ()
    extents: Tuple[AccessField, ...] = ()
    predicate: Optional[AccessField] = None
    effect_selectors: Tuple[Optional[AccessField], ...] = ()


@dataclass(frozen=True, eq=False)
class AccessProjection:
    execution_status: str = 'not_run'
    reason: str = 'source_query_inventory_unavailable'
    accesses: Tuple[ProjectedAccess, ...] = ()
    queries: Optional[StructureQueryLog] = field(default=None, repr=False)


@dataclass(frozen=True, eq=False)
class DependencyEndpoint:
    endpoint_id: str
    site: OperationSite
    node: ContextNode
    context_ref: str
    issuer_ref: Any
    issuer_status: str
    access_refs: Tuple[str, ...]


@dataclass(frozen=True, eq=False)
class IterationConstraint:
    """Native axis identities/conditions, not printed variable-name bindings."""
    source_axis: Any
    target_axis: Any
    distance: Any
    condition: Any = None


@dataclass(frozen=True, eq=False)
class DependencyRelation:
    relation_id: str
    source: str
    target: str
    source_point: str
    target_point: str
    kind: str
    iteration_scope: str
    interpretation: str
    provenance: str
    iterations: Tuple[IterationConstraint, ...] = ()
    conditions: Tuple[Any, ...] = field(default=(), compare=False)
    boundaries: Tuple[Any, ...] = ()

    def __post_init__(self):
        if self.source_point not in ('issue', 'start', 'completion') or self.target_point not in ('issue', 'start', 'completion'):
            raise ValueError('relation event points must be explicit')
        if self.kind not in ('RAW', 'WAR', 'WAW', 'issue_order', 'synchronization'):
            raise ValueError('unknown relation kind')
        if self.interpretation not in ('precise', 'conservative') or not self.provenance:
            raise ValueError('relation interpretation and provenance are required')
        if self.iteration_scope not in ('same_execution', 'relative', 'scope_boundary', 'unresolved'):
            raise ValueError('explicit iteration scope is required')
        if self.iteration_scope == 'scope_boundary' and not self.boundaries:
            raise ValueError('scope-boundary relations require explicit iteration selectors')
        if self.iteration_scope == 'relative' and (not self.iterations or any(
                type(i.distance) is not int or i.source_axis is None or i.target_axis is None for i in self.iterations)):
            raise ValueError('relative relations require known integer distances and axis identities')
        if self.iteration_scope == 'same_execution' and self.iterations:
            raise ValueError('same-execution relations cannot carry relative iteration constraints')
        if self.iteration_scope == 'unresolved' and self.interpretation == 'precise':
            raise ValueError('unknown iteration relation cannot be precise')


@dataclass(frozen=True)
class DependencyIssue:
    code: str
    scope: str
    endpoints: Tuple[str, ...]
    explanation: str


@dataclass(frozen=True, eq=False)
class DependencyResult:
    structure: StructureResult = field(repr=False)
    endpoints: Tuple[DependencyEndpoint, ...] = ()
    relations: Tuple[DependencyRelation, ...] = ()
    issues: Tuple[DependencyIssue, ...] = ()
    relation_status: str = 'not_run'
    relation_reason: str = 'dependency_inference_not_implemented'
    access_projection: AccessProjection = field(default_factory=AccessProjection)
    ordinary: Any = field(default=None, repr=False)
    scalar_accesses: Tuple[Any, ...] = ()

    def __post_init__(self):
        ids = [e.endpoint_id for e in self.endpoints]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate dependency endpoint identity')
        refs = [r.relation_id for r in self.relations]
        if len(refs) != len(set(refs)):
            raise ValueError('duplicate dependency relation identity')
        if self.relation_status not in ('not_run', 'completed'):
            raise ValueError('unsupported relation execution status')
        if self.relation_status == 'not_run' and (self.relations or not self.relation_reason):
            raise ValueError('unexecuted inference requires a reason and no asserted relations')
        for relation in self.relations:
            if relation.source not in ids or relation.target not in ids:
                raise ValueError('relation references missing endpoint')
        for issue in self.issues:
            if any(endpoint not in ids for endpoint in issue.endpoints):
                raise ValueError('issue references missing endpoint')

    @property
    def coverage_status(self):
        if self.relation_status == 'not_run':
            return 'not_assessed'
        return 'limited' if self.issues or any(r.iteration_scope == 'unresolved' for r in self.relations) else 'complete'
