"""Adapt solved P2 products to one final output. No dependency inference."""
from .contracts import PipelinePlan, PipelineOutput, pipeline_boundary
from ...model_facts import Pipeline, Dependency
from ..pipeline_contracts import PipelineAnalysis


def _ordinary_plans(analysis):
    from .findings import inherited_requirements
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
        protocols = getattr(p.same_round, 'protocols', None)
        boundary = pipeline_boundary(pipeline,
            entry_protocol=getattr(protocols, 'entry_requirements', ()),
            exit_protocol=getattr(protocols, 'exit_requirements', ()))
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
        result.append(PipelinePlan(p.scope_id,p.node.node_id,p.origin,b.header_instance_ids,
            b.body_instance_ids,pipeline,getattr(closure,'trip_count',None),'loop:'+p.node.source,
            domain,requirements=tuple(issues),findings=findings,
            inherited_report=inherited_requirements(p), boundary=boundary))
    return tuple(result)


def assemble_pipeline_output(analysis, projections=()):
    """End source-specific adaptation before P3; preserve unavailable products."""
    if not isinstance(analysis, PipelineAnalysis):
        raise TypeError('output assembly requires raw PipelineAnalysis')
    instances = {i.instance_id:i for i in analysis.execution.instances}
    bindings = {b.scope_id:b for b in analysis.scope_bindings}
    raw_scopes = {p.scope_id for p in analysis.plans}
    raw_body = [i for b in analysis.scope_bindings for i in b.body_instance_ids]
    raw_outside = [i.instance_id for i in analysis.outside_instances]
    if (len(instances) != len(analysis.execution.instances) or
            len(bindings) != len(analysis.scope_bindings) or len(raw_scopes) != len(analysis.plans) or
            raw_scopes != set(bindings) or len(set(raw_body)) != len(raw_body) or
            not set(raw_body) <= instances.keys()):
        raise ValueError('duplicate or inconsistent raw P2 inventory')
    if len(set(raw_outside)) != len(raw_outside) or set(raw_outside) != instances.keys() - set(raw_body):
        raise ValueError('raw P2 outside inventory disagrees with scope ownership')
    scopes = {s.scope_id:s for s in analysis.execution.ws_scopes}
    projected = {p.scope_id:p for p in projections}
    raw_ws = {p.scope_id:p for p in analysis.ws_plans}
    if len(scopes) != len(analysis.execution.ws_scopes) or len(raw_ws) != len(analysis.ws_plans):
        raise ValueError('duplicate WS source scope')
    if len(projected) != len(projections):
        raise ValueError('duplicate WS projection')
    if (projected.keys() | raw_ws.keys()) - scopes.keys():
        raise ValueError('unowned WS projection or solver result')
    def walk(node):
        yield node
        for _, child in node.children:
            yield from walk(child)
    nodes = {n.node_id:n for n in walk(analysis.execution.root)}
    result = list(_ordinary_plans(analysis))
    for scope in scopes.values():
        node = nodes.get(scope.boundary_ref)
        if node is None:
            raise ValueError('WS source boundary missing')
        body = tuple(i for n in walk(node) for i in n.operations)
        projection = projected.get(scope.scope_id)
        if projection is None:
            from ....progress import fact
            from ..ws_dependency.reporting import ws_dependency_report
            solver = raw_ws.get(scope.scope_id)
            source = ws_dependency_report(solver) if solver is not None else dict(
                prepared_diagnostics=fact(getattr(scope, 'diagnostics', ())),
                prepared_assumptions=fact(getattr(scope, 'assumptions', ())),
                solver_status='not_run')
            requirements = ((scope.scope_id, 'ws_periodic_projection_missing'),)
            result.append(PipelinePlan(scope.scope_id, scope.boundary_ref, 'ws', (), body,
                None, None, requirements=requirements, findings=source,
                inherited_report=dict(scope_id=scope.scope_id, findings=requirements, source_report=source)))
        else:
            result.append(PipelinePlan(scope.scope_id, scope.boundary_ref, projection.origin, (), body,
                projection.pipeline, projection.trip_count, coordinate_ref=projection.coordinate_ref,
                operations=projection.operations, external_instances=projection.external_instances,
                requirements=projection.requirements, findings=projection.report,
                inherited_report=dict(scope_id=scope.scope_id, findings=projection.requirements,
                                      source_report=projection.report),
                prologue=getattr(projection, 'prologue', None),
                epilogue=getattr(projection, 'epilogue', None)))
    represented = {p.boundary_ref for p in result}
    if any(n.kind == 'ws_scope' and n.node_id not in represented for n in nodes.values()):
        raise ValueError('WS source boundary missing from P2 output')
    bodies = {i for p in result for i in p.body_instance_ids}
    outside = tuple(i for i in analysis.execution.instances if i.instance_id not in bodies)
    return PipelineOutput(analysis.execution, tuple(result), analysis.deferred_scopes, outside)

