"""P3-C: reference substitution and structural assembly; no semantic solver."""
from ...scoped_context import loop_domain_report
from .contracts import AssembledRegion, CompositionResult
from ..pipeline_output.findings import inherited_requirements


def assemble_regions(layout, analysis):
    if analysis.layout is not layout or analysis.input_identity != layout.input_identity:
        raise ValueError('P3-C requires the P3-B product of this exact layout')
    plans = {p.scope_id: p for p in layout.pipeline_analysis.plans}

    def visit(node):
        evaluation = analysis.evaluations.get(node.region_id)
        position = ('before_body_once_per_invocation' if node.kind in ('outer_loop', 'analyzed_loop')
                    else 'at_original_local_evaluation_before_children') if evaluation else None
        original = node.source_node.original
        loop = getattr(original, 'loop', None)
        domain = loop_domain_report(loop) if loop is not None else None
        inherited, completion = None, None
        count = getattr(loop, 'numeric_extent', None)
        if node.kind == 'analyzed_loop':
            plan = plans[node.scope_id]
            inherited = inherited_requirements(plan)
            closure = plan.cross_round
            count = closure.trip_count if closure is not None else None
            domain = dict(source=domain, effective=plan.node.effective_domain,
                          resolved=None if closure is None else dict(axis_ref=closure.axis_ref,
                          minimum=closure.minimum, extent=closure.extent, trip_count=closure.trip_count))
        if node.kind in ('analyzed_loop', 'outer_loop') and count != 0:
            completion = dict(rule='p3_loop_completion', event='done', loop_id=node.region_id,
                              condition='body executes' if count is None else 'nonzero body',
                              assumption='all operations in the executed body complete at loop.done')
        grouped = node.source_node.kind in ('participant_group', 'guarded_group')
        gaps = ((node.region_id, 'group_backend_binding_deferred'),) if grouped and node.kind == 'group' else ()
        ordering = ('complete_before_next' if node.kind == 'sequence' else
                    'serial_repetition' if node.kind == 'outer_loop' else
                    'preserve_group_roles' if node.kind == 'group' else 'atomic')
        return AssembledRegion(node.region_id, node.kind,
            tuple((role, visit(child)) for role, child in node.children),
            segment_ref=node.segment_id, p2_ref=node.scope_id,
            evaluation_ref=node.region_id if evaluation else None, evaluation_position=position,
            ordering=ordering, source_kind=node.source_node.kind, diagnostics=gaps,
            loop_domain=domain, inherited=inherited, loop_completion=completion)

    return CompositionResult(layout, analysis, visit(layout.root))
