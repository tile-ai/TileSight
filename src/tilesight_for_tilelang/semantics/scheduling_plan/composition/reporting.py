"""Detached P3-A reports, separate from semantic completion or latency."""
from collections import Counter

from ....progress import fact
from ...scoped_context import loop_domain_report
from ...issuers import context_reference


def region_composition_report(result):
    def walk(node):
        yield node
        for _, child in node.children:
            yield from walk(child)
    nodes = tuple(walk(result.root))
    diagnostics = tuple(dict.fromkeys((*result.diagnostics,
        *(d for node in nodes for d in node.diagnostics))))
    assumptions = tuple(dict.fromkeys(a for node in nodes for a in node.assumptions))
    relations = tuple(dict.fromkeys(e for node in nodes for e in node.relations))
    layout = result.layout
    inherited = sum(len((n.inherited or {}).get('findings', ())) for n in nodes)
    deferred = sum(n.kind == 'deferred' for n in nodes)
    unknown = len(set(e for n in nodes for e in n.boundary.unknown_effects))
    p1_findings = len(layout.pipeline_analysis.execution.diagnostics)
    p2_assumptions = sum(t.disposition == 'assumed' for n in nodes
                         for t in (n.inherited or {}).get('treatments', ()))
    p2_assumptions += sum(len((n.inherited or {}).get('relation_assumptions', ())) for n in nodes)
    completions = tuple(n.loop_completion for n in nodes if n.loop_completion is not None)
    return fact(dict(schema='tilesight-region-composition/v1', input_identity=layout.input_identity,
        summary=dict(stage='region-composition', execution_status='completed',
            coverage_status='limited' if diagnostics or inherited or deferred or unknown or p1_findings else
                            'complete_with_assumptions' if assumptions or p2_assumptions or completions else 'complete',
            local_coverage_status='limited' if diagnostics else 'complete_with_assumptions' if assumptions or completions else 'complete',
            loop_completion_assumption_count=len(completions),
            loop_closed_protocol_count=sum(len(c['closed_protocols']) for c in completions),
            inherited_requirement_count=inherited, inherited_assumption_count=p2_assumptions,
            unknown_effect_count=unknown,
            segment_count=len(result.segments), region_count=len(nodes), relation_count=len(relations),
            diagnostic_count=len(diagnostics), assumption_count=len(assumptions),
            consumed_instance_count=len(result.consumed_instances),
            deferred_region_count=deferred,
            analyzed_loop_count=len(layout.pipeline_analysis.plans),
            outer_loop_count=sum(n.kind == 'outer_loop' for n in nodes),
            program_emission='not_run', latency='not_run'),
        tree=result.root, segments=result.segments, relations=relations,
        consumed_instances=result.consumed_instances, diagnostics=diagnostics, assumptions=assumptions,
        loop_completion_assumptions=completions,
        inherited_context=dict(p1_diagnostics=layout.pipeline_analysis.execution.diagnostics,
                               p2_deferred_scopes=layout.pipeline_analysis.deferred_scopes),
        event_convention='Loop region start denotes body entry after separately owned header instances; '
                         'P3 independently assumes all executed body operations complete at loop.done; P2 facts remain unchanged.',
        interpretation='Single-execution segment relations and hierarchical boundary composition. '
            'Backend serial projections and loop completion are modeling rules, not observed synchronization. '
            'Asynchronous effects outside a completed loop body remain explicit. '
            'No Program emission, resource/timing binding or latency evaluation.'))


def region_layout_report(layout):
    analysis = layout.pipeline_analysis
    kinds = Counter()

    def source(node):
        original = node.original
        return dict(node_id=node.node_id, kind=node.kind, source=node.source,
                    occurrence=node.occurrence, reason=node.reason,
                    local_instance_ids=node.operations,
                    loop=loop_domain_report(original.loop) if original is not None and original.loop is not None else None,
                    effective_domain=fact(node.effective_domain),
                    context_ref=context_reference(node.occurrence),
                    participation=fact(original.participation) if original is not None else None,
                    execution_condition=fact(original.execution_condition) if original is not None else None)

    def grouped(node):
        return dict(source(node), children=[dict(role=role, node=grouped(child))
                                            for role, child in node.children])

    def tree(node):
        kinds[node.kind] += 1
        return dict(region_id=node.region_id, kind=node.kind, source=source(node.source_node),
                    local_instance_ids=node.local_instance_ids, scope_id=node.scope_id,
                    segment_id=node.segment_id,
                    children=[dict(role=role, node=tree(child)) for role, child in node.children])

    root = tree(layout.root)
    instances = {i.instance_id: i for i in analysis.execution.instances}
    sources = {o.operation_id: o for o in analysis.execution.operations}
    # Other stage artifacts contain full operation/access records. Preserve
    # stable references, issuer/context and expression placement in this view.
    placements = []
    for ownership in layout.ownership:
        instance = instances[ownership.instance_id]
        operation = sources[instance.source_operation_id]
        placements.append(dict(fact(ownership), source_operation_id=operation.operation_id,
            source_owner=instance.owner, expression_path=fact(operation.site.expression_path),
            issuer_ref=operation.issuer.issuer_ref if operation.issuer else None,
            participants=fact(instance.participants), bindings=fact(instance.bindings)))
    return fact(dict(schema='tilesight-region-layout/v1', input_identity=layout.input_identity,
        summary=dict(stage='region-layout', execution_status='completed',
                     coverage_status='limited' if layout.diagnostics else 'complete',
                     node_kinds=dict(kinds), segment_count=len(layout.segments),
                     empty_region_count=kinds['empty'],
                     analyzed_loop_count=len(analysis.plans), outer_loop_count=kinds['outer_loop'],
                     deferred_region_count=kinds['deferred'], instance_count=len(analysis.execution.instances),
                     ownership_count=len(placements), diagnostic_count=len(layout.diagnostics),
                     segment_analysis='not_run', program_emission='not_run', latency='not_run'),
        tree=root, segments=[dict(segment_id=s.segment_id, parent_region_id=s.parent_region_id,
                                 enclosing_loop_ids=s.enclosing_loop_ids, instance_ids=s.instance_ids,
                                 body=[dict(role=role, node=grouped(n)) for role, n in s.body],
                                 relation_analysis='not_run') for s in layout.segments],
        p2_references=[dict(scope_id=p.scope_id, origin=p.origin, relation_status=p.relation_status,
                            binding=fact(b)) for p, b in
                       ((p, next(b for b in analysis.scope_bindings if b.scope_id == p.scope_id))
                        for p in analysis.plans)],
        ownership=placements, diagnostics=layout.diagnostics,
        inherited_context=dict(p1_diagnostics=fact(analysis.execution.diagnostics),
                               p2_deferred_scopes=fact(analysis.deferred_scopes)),
        interpretation='Layout completion confirms structural ownership only; upstream findings and deferred WS remain visible. Empty regions have no registered instances; they are not a proof of zero runtime effects.'))
