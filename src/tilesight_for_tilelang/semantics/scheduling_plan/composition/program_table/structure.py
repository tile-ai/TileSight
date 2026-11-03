"""Copy produced regions/constraints into the closed P3 handoff."""
import json
from .contracts import ProgramTable, Region, Pipeline, Dependency


def finalize_structure(composition, operations=(), *, launch=None, outer_trip_counts=None):
    """No dependency inference; upstream references end at this boundary."""
    from .....progress import fact
    layout = composition.layout
    plans = {p.scope_id: p for p in layout.pipeline_output.plans}
    counts = dict(outer_trip_counts or {})
    outer = {l.loop_id for l in layout.loops.values() if not l.p2_scope_ref}
    if counts.keys() - outer:
        raise ValueError('outer trip count references an unknown outer loop')
    requirements = list(composition.target_requirements)
    pipelines = {}

    def pipeline(identity, members, edges, stages=None, serial=False):
        deps = tuple(dict.fromkeys(Dependency(e.source, e.source_event, e.target,
                                              e.target_event, e.distance) for e in edges))
        pipelines[identity] = Pipeline(identity, tuple(members), deps, stages, serial)
        return Region(identity + ':body', 'serial' if serial else 'pipeline', pipeline=identity)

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
                projection = plans[loop.p2_scope_ref]
                requirements.extend(projection.requirements)
                if projection.pipeline is None:
                    return Region(node.region_id, 'deferred')
                body = pipeline(projection.pipeline.pipeline_id, projection.pipeline.operations,
                                projection.pipeline.dependencies, projection.pipeline.stages)
                count = projection.trip_count
                # External events are references to costs owned before this boundary.
                preceding = []
                for item in layout.chains[loop.parent_chain].items:
                    if item.item_id == loop.boundary_item:
                        break
                    if item.kind == 'operations':
                        preceding.extend(item.instance_ids)
                for identity in projection.external_instances:
                    if identity not in preceding:
                        requirements.append((identity, 'external_work_owner_not_preceding'))
            else:
                if len(node.children) != 1 or node.children[0][0] != 'body':
                    raise ValueError('outer loop must have one reconstructed body')
                body = walk(node.children[0][1])
                count = counts.get(loop.loop_id)
            if type(count) is not int or count < 0:
                requirements.append((loop.loop_id, 'numeric_trip_count_missing'))
                count = None
            coordinate = projection.coordinate_ref if loop.p2_scope_ref else 'loop:' + loop.source
            result = Region(node.region_id, 'loop', (body,), trip_count=count, coordinate_ref=coordinate)
            if loop.p2_scope_ref and (projection.prologue or projection.epilogue):
                def once(p):
                    if p.serial:
                        return pipeline(p.pipeline_id,p.operations,p.dependencies,p.stages,serial=True)
                    return Region(p.pipeline_id + ':once', 'loop',
                        (pipeline(p.pipeline_id, p.operations, p.dependencies, p.stages),), trip_count=1)
                children = ((once(projection.prologue),) if projection.prologue else ()) + (result,) + (
                    (once(projection.epilogue),) if projection.epilogue else ())
                result = Region(node.region_id + ':regions', 'sequence', children)
            return result
        return Region(node.region_id, 'deferred')

    root = walk(composition.root)
    findings = [
        ('relations', composition.relations), ('inactive_items', composition.inactive_items),
        ('assembly_diagnostics', composition.diagnostics),
        ('chain_assumptions', composition.analysis.assumptions),
        ('chain_diagnostics', composition.analysis.diagnostics),
        ('chain_source_findings', composition.analysis.source_findings),
        ('layout_diagnostics', layout.diagnostics),
        ('pipeline_deferred_scopes', layout.pipeline_output.deferred_scopes)]
    execution = layout.pipeline_output.execution
    findings.extend((('P1_diagnostics', execution.diagnostics),
                     ('representative_cta', execution.representative_cta)))
    for p in plans.values():
        findings.append(('P2:' + p.scope_id, p.findings))
        findings.append(('P2-boundary:' + p.scope_id, p.boundary))
        if p.pipeline is None:
            findings.append(('unprojected_input:' + p.scope_id, dict(
                header_instance_ids=p.header_instance_ids, body_instance_ids=p.body_instance_ids,
                external_instances=p.external_instances, requirements=p.requirements)))
    ledger = tuple((name, json.dumps(fact(value), sort_keys=True)) for name, value in findings)
    return ProgramTable(composition.input_identity, root, tuple(pipelines.values()), tuple(operations),
                        launch, tuple(requirements), ledger)
