"""P3 intake: adapt solved products once to a common analyzed-loop contract."""
from dataclasses import dataclass
from .program_table.contracts import Pipeline, Dependency


@dataclass(frozen=True)
class AnalyzedLoopInput:
    scope_id: str
    boundary_ref: str
    origin: str
    header_instance_ids: tuple
    body_instance_ids: tuple
    pipeline: Pipeline | None
    trip_count: int | None
    coordinate_ref: str | None = None
    resolved_domain: tuple | None = None
    operations: tuple = ()
    external_instances: tuple = ()
    requirements: tuple = ()
    findings: object = None
    inherited_report: object = None

    def __post_init__(self):
        if self.pipeline is None and (not self.requirements or self.trip_count is not None or
                                     self.coordinate_ref is not None or self.operations):
            raise ValueError('unprojected analyzed loop requires findings and no executable placeholders')


def ordinary_loop_inputs(analysis):
    from .inherited import inherited_requirements
    bindings = {b.scope_id:b for b in analysis.scope_bindings}
    result = []
    for p in analysis.plans:
        b = bindings[p.scope_id]
        closure = p.cross_round
        issues = []
        if p.same_round is None or closure is None:
            issues.append((p.scope_id,'pipeline_relation_product_missing'))
        if p.deferred_instances or p.deferred_regions:
            issues.append((p.scope_id,'pipeline_deferred_content'))
        edges = tuple(getattr(p.same_round,'relations',())) + tuple(getattr(closure,'relations',()))
        pipeline = Pipeline(p.scope_id, tuple(e.endpoint_id for e in p.endpoints),
            tuple(dict.fromkeys(Dependency(e.source,e.source_event,e.target,e.target_event,e.distance) for e in edges)),
            p.node.stages)
        domain = None if closure is None else tuple(getattr(closure,k,None) for k in ('axis_ref','minimum','extent','trip_count'))
        findings = dict(inherited=p.inherited_diagnostics, relation_status=p.relation_status,
            deferred_instances=tuple(i.instance_id for i in p.deferred_instances),
            deferred_regions=tuple(n.node_id for n in p.deferred_regions),
            same_round_diagnostics=getattr(p.same_round,'diagnostics',()),
            same_round_source_findings=getattr(p.same_round,'source_findings',()),
            same_round_relations=getattr(p.same_round,'relations',()),
            cross_round_diagnostics=getattr(closure,'diagnostics',()),
            cross_round_relations=getattr(closure,'relations',()),
            cross_round_participation_findings=getattr(closure,'participation_findings',()),
            cross_round_memory_assumptions=getattr(getattr(closure,'memory',None),'assumptions',()),
            iteration_treatment=getattr(closure,'iteration_treatment',None))
        result.append(AnalyzedLoopInput(p.scope_id,p.node.node_id,p.origin,b.header_instance_ids,
            b.body_instance_ids,pipeline,getattr(closure,'trip_count',None),'loop:'+p.node.source,
            domain,requirements=tuple(issues),findings=findings,
            inherited_report=inherited_requirements(p)))
    return tuple(result)


def prepare_loop_inputs(analysis, projections=()):
    """Source-specific identity adaptation ends here; A/B/C do not solve WS."""
    result = list(ordinary_loop_inputs(analysis))
    scopes = {s.scope_id:s for s in analysis.execution.ws_scopes}
    def walk(node):
        yield node
        for _,child in node.children:
            yield from walk(child)
    nodes = {n.node_id:n for n in walk(analysis.execution.root)}
    for projection in projections:
        scope = scopes[projection.scope_id]
        node = nodes[scope.boundary_ref]
        body = tuple(i for n in walk(node) for i in n.operations)
        result.append(AnalyzedLoopInput(scope.scope_id,scope.boundary_ref,projection.origin,(),body,
            projection.pipeline,projection.trip_count,coordinate_ref=projection.coordinate_ref,operations=projection.operations,
            external_instances=projection.external_instances,requirements=projection.requirements,
            findings=projection.report,
            inherited_report=dict(scope_id=scope.scope_id, findings=projection.requirements,
                                  source_report=projection.report)))
    for field in ('scope_id','boundary_ref'):
        keys = [getattr(p,field) for p in result]
        if len(keys)!=len(set(keys)):
            raise ValueError('duplicate analyzed loop '+field)
    return tuple(result)
