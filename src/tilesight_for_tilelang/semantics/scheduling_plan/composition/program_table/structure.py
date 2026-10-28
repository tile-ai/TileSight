"""Copy produced regions/constraints into the closed P3 handoff."""
import json
from .contracts import ProgramTable, Region, Pipeline, Dependency


def finalize_structure(composition, operations=(), *, launch=None, outer_trip_counts=None):
    """No dependency inference; upstream references end at this boundary."""
    from .....progress import fact
    layout = composition.layout
    plans = {p.scope_id: p for p in layout.pipeline_analysis.plans}
    counts = dict(outer_trip_counts or {})
    outer = {l.loop_id for l in layout.loops.values() if not l.p2_scope_ref}
    if counts.keys() - outer:
        raise ValueError('outer trip count references an unknown outer loop')
    requirements = list(composition.target_requirements)
    pipelines = {}

    def pipeline(identity, members, edges, stages=None):
        deps = tuple(dict.fromkeys(Dependency(e.source, e.source_event, e.target,
                                              e.target_event, e.distance) for e in edges))
        pipelines[identity] = Pipeline(identity, tuple(members), deps, stages)
        return Region(identity + ':body', 'pipeline', pipeline=identity)

    def walk(node):
        if node.kind == 'sequence':
            return Region(node.region_id, 'sequence', tuple(walk(c) for _, c in node.children))
        if node.kind == 'segment':
            s = composition.segments[node.reference]
            body = pipeline(s.segment_id, s.instance_ids, s.dependencies)
            return Region(node.region_id, 'loop', (body,), trip_count=1)
        if node.kind in ('analyzed_loop', 'outer_loop'):
            loop = layout.loops[node.reference]
            if loop.p2_scope_ref:
                p = plans[loop.p2_scope_ref]
                if p.same_round is None or p.cross_round is None:
                    requirements.append((loop.loop_id, 'pipeline_relation_product_missing'))
                if p.deferred_instances or p.deferred_regions:
                    requirements.append((loop.loop_id, 'pipeline_deferred_content'))
                edges = tuple(getattr(p.same_round, 'relations', ())) + tuple(getattr(p.cross_round, 'relations', ()))
                body = pipeline(p.scope_id, (e.endpoint_id for e in p.endpoints), edges, p.node.stages)
                count = getattr(p.cross_round, 'trip_count', None)
            else:
                if len(node.children) != 1 or node.children[0][0] != 'body':
                    raise ValueError('outer loop must have one reconstructed body')
                body = walk(node.children[0][1])
                count = counts.get(loop.loop_id)
            if type(count) is not int or count < 0:
                requirements.append((loop.loop_id, 'numeric_trip_count_missing'))
                count = None
            return Region(node.region_id, 'loop', (body,), trip_count=count, coordinate_ref='loop:' + loop.source)
        return Region(node.region_id, 'deferred')

    root = walk(composition.root)
    findings = [
        ('relations', composition.relations), ('inactive_items', composition.inactive_items),
        ('assembly_diagnostics', composition.diagnostics),
        ('chain_assumptions', composition.analysis.assumptions),
        ('chain_diagnostics', composition.analysis.diagnostics),
        ('chain_source_findings', composition.analysis.source_findings),
        ('layout_diagnostics', layout.diagnostics),
        ('pipeline_deferred_scopes', layout.pipeline_analysis.deferred_scopes)]
    execution = layout.pipeline_analysis.execution
    findings.extend((('P1_diagnostics', execution.diagnostics),
                     ('representative_cta', execution.representative_cta)))
    for p in plans.values():
        findings.append(('P2:' + p.scope_id, {
            'inherited': p.inherited_diagnostics, 'relation_status': p.relation_status,
            'deferred_instances': tuple(i.instance_id for i in p.deferred_instances),
            'deferred_regions': tuple(n.node_id for n in p.deferred_regions),
            'same_round_diagnostics': getattr(p.same_round, 'diagnostics', ()),
            'same_round_source_findings': getattr(p.same_round, 'source_findings', ()),
            'same_round_relations': getattr(p.same_round, 'relations', ()),
            'cross_round_diagnostics': getattr(p.cross_round, 'diagnostics', ()),
            'cross_round_relations': getattr(p.cross_round, 'relations', ()),
            'cross_round_participation_findings': getattr(p.cross_round, 'participation_findings', ()),
            'cross_round_memory_assumptions': getattr(getattr(p.cross_round, 'memory', None), 'assumptions', ()),
            'iteration_treatment': getattr(p.cross_round, 'iteration_treatment', None)}))
    ledger = tuple((name, json.dumps(fact(value), sort_keys=True)) for name, value in findings)
    return ProgramTable(composition.input_identity, root, tuple(pipelines.values()), tuple(operations),
                        launch, tuple(requirements), ledger)
