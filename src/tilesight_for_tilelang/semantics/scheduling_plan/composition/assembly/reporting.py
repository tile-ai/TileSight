"""C diagnostics and target requirements are separate from upstream evidence."""
from collections import Counter
from .....progress import fact
from ..chains.reporting import chain_analysis_report


def composition_report(result):
    def walk(n):
        yield n
        for _, child in n.children:
            yield from walk(child)
    nodes = tuple(walk(result.root))
    local = chain_analysis_report(result.analysis)
    inherited = tuple(p.inherited_report or dict(scope_id=p.scope_id, findings=p.requirements)
                      for p in result.layout.pipeline_output.plans)
    findings = sum(len(p['findings']) for p in inherited)
    deferred = sum(n.kind == 'deferred' for n in nodes)
    assumptions = tuple(dict(endpoint=b.endpoint_id, loop=b.loop_ref, rule=b.assumption)
                        for b in result.analysis.boundaries.values())
    target = tuple(dict.fromkeys((*result.target_requirements,
                   *(r for p in result.layout.pipeline_output.plans for r in p.requirements))))
    diagnostics = (*result.analysis.diagnostics, *result.diagnostics)
    limited = bool(diagnostics or target or findings or result.layout.pipeline_output.execution.diagnostics)
    return fact(dict(schema='tilesight-chain-composition/v1', canonical_product='composed_chains',
        input_identity=result.input_identity,
        summary=dict(local['summary'], stage='region-composition',
            coverage_status='limited' if limited else 'complete_with_assumptions' if local['assumptions'] else 'complete',
            assembly_status='limited' if result.diagnostics else 'complete',
            assembly_diagnostic_count=len(result.diagnostics), diagnostic_count=len(diagnostics),
            target_requirement_count=len(target), target_projection_status='pending' if target else 'ready',
            segment_count=len(result.segments), region_count=len(nodes),
            relation_dispositions=dict(Counter(r.disposition for r in result.relations)),
            analyzed_loop_count=len(result.layout.pipeline_output.plans),
            outer_loop_count=sum(n.kind == 'outer_loop' for n in nodes),
            deferred_region_count=deferred, inherited_requirement_count=findings,
            loop_completion_assumption_count=len(assumptions), segmentation='completed',
            program_emission='not_run', latency='not_run'),
        tree=result.root, segments=result.segments, placements=result.placements, relations=result.relations,
        inactive_items=result.inactive_items,
        loops=result.layout.loops, groups=result.layout.groups, contexts=result.layout.contexts,
        consumed_instances=result.analysis.consumed_instances, ownership=result.layout.ownership,
        diagnostics=diagnostics, assembly_diagnostics=result.diagnostics,
        local_diagnostics=result.analysis.diagnostics, target_requirements=target,
        assumptions=local['assumptions'], loop_completion_assumptions=assumptions,
        inherited_requirements=inherited, inherited_context=local['inherited_context'],
        upstream_report_refs=('execution_structure','pipeline_output','region_layout','region_segments'),
        interpretation='C preserves every B edge with its disposition and references every P2 loop. '
            'Group boundaries are not completion fences. Target requirements do not indicate an assembly failure. '
            'Full protocols, source findings, treatments and scalar references remain in the upstream reports. '
            'No Program emission or latency has run.'))
