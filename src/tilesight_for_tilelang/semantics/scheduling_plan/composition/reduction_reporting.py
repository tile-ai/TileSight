"""Detached canonical A report; no legacy segmentation or backend claim."""
from dataclasses import fields
from ....progress import fact


def reduction_report(plan):
    analysis = plan.pipeline_output
    execution = analysis.execution
    def item_report(item):
        result = {f.name: getattr(item, f.name) for f in fields(item) if f.name != 'source_node'}
        result['operation_order'] = 'original_P1_tree; not inferred from instance tuple order'
        return result
    chains = {key: dict(chain_id=value.chain_id, parent_loop=value.parent_loop,
                        ordering=value.ordering, items=[item_report(i) for i in value.items])
              for key, value in plan.chains.items()}
    items = [i for c in plan.chains.values() for i in c.items]
    participants = sum(g.composition == 'unordered_participant_variants' for g in plan.groups.values())
    conditions = sum(c.execution_condition is not None for c in plan.contexts.values())
    return fact(dict(schema='tilesight-region-reduction/v1', input_identity=plan.input_identity,
        canonical_product='reduction_chains', root_chain=plan.root_chain,
        summary=dict(stage='region-layout', execution_status='completed',
            coverage_status='limited' if plan.diagnostics else 'complete',
            chain_count=len(chains), loop_record_count=len(plan.loops), group_count=len(plan.groups),
            participant_group_count=participants, condition_context_count=conditions,
            context_count=len(plan.contexts), reduction_count=len(plan.reductions),
            operation_bundle_count=sum(i.kind == 'operations' for i in items),
            analyzed_loop_count=len(plan.pipeline_output.plans),
            outer_loop_count=sum(l.p2_scope_ref is None for l in plan.loops.values()),
            deferred_region_count=sum(i.kind == 'deferred' for i in items),
            inactive_region_count=sum(i.kind == 'inactive' for i in items),
            instance_count=len(execution.instances), ownership_count=len(plan.ownership),
            diagnostic_count=len(plan.diagnostics), segmentation='deferred_to_P3_C',
            segment_analysis='not_run', program_emission='not_run', latency='not_run'),
        chains=chains, loops=plan.loops, groups=plan.groups, contexts=plan.contexts,
        ownership=plan.ownership, reductions=plan.reductions, diagnostics=plan.diagnostics,
        instance_facts=[dict(instance_id=i.instance_id, source_operation_id=i.source_operation_id,
                            participants=i.participants, bindings=i.bindings,
                            cost_weight=i.cost_weight, aggregation_ref=i.aggregation_ref,
                            disposition=i.disposition, workload_ref=i.source_operation_id)
                        for i in execution.instances],
        inherited_context=dict(p1_diagnostics=execution.diagnostics, p2_deferred_scopes=analysis.deferred_scopes,
            analyzed_loops=[dict(scope_id=p.scope_id, requirements=p.requirements,
                                findings=p.inherited_report) for p in plan.pipeline_output.plans]),
        interpretation='A reduces structural containment, not timing or workload. '
            'Loop records reconstruct original nesting, headers, counts and P2 references. '
            'Participant variants are not serial repetitions. Unresolved guards remain annotated. '
            'B/C and default model are not migrated by this report.'))
