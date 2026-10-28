"""Detached B report: chain constraints, boundaries and retained source findings."""
from .....progress import fact


def chain_analysis_report(analysis):
    a = analysis.layout
    deferred = sum(i.kind == 'deferred' for c in a.chains.values() for i in c.items)
    operations = []
    for value in analysis.operations:
        endpoint = value.endpoint; op, instance = endpoint.operation, endpoint.instance
        operations.append(dict(instance_id=endpoint.endpoint_id,
            source_operation_id=instance.source_operation_id, workload_ref=instance.source_operation_id,
            name=op.site.name, source=op.site.source, expression_path=op.site.expression_path,
            issuer_ref=op.issuer.issuer_ref if op.issuer else None,
            participants=value.domain, active=value.active, bindings=instance.bindings,
            cost_weight=instance.cost_weight, aggregation_ref=instance.aggregation_ref,
            reads=value.reads, writes=value.writes, treatments=value.treatments))
    assumptions = (*analysis.assumptions, *(d for edge in analysis.dependencies for d in edge.decisions),
                   *(t for item in analysis.operations for t in item.treatments if t.disposition == 'assumed'))
    local = 'limited' if analysis.diagnostics else 'complete_with_assumptions' if assumptions else 'complete'
    return fact(dict(schema='tilesight-chain-analysis/v1', input_identity=analysis.input_identity,
        canonical_product='chain_dependencies',
        summary=dict(stage='region-segments', execution_status='completed',
            coverage_status='limited' if deferred else local, local_coverage_status=local,
            chain_count=len(analysis.chains), boundary_count=len(analysis.boundaries),
            group_count=len(analysis.groups), segment_count=0, evaluation_count=0,
            relation_count=len(analysis.dependencies), diagnostic_count=len(analysis.diagnostics),
            assumption_count=len(assumptions), source_finding_count=len(analysis.source_findings),
            deferred_region_count=deferred, consumed_instance_count=len(analysis.consumed_instances),
            segmentation='deferred_to_P3_C', program_emission='not_run', latency='not_run'),
        chains=analysis.chains, operations=operations, dependencies=analysis.dependencies,
        boundaries=analysis.boundaries, groups=analysis.groups,
        completion_frontiers=analysis.completion_frontiers,
        consumed_instances=analysis.consumed_instances, diagnostics=analysis.diagnostics,
        assumptions=assumptions, source_findings=analysis.source_findings,
        protocols=analysis.protocols, collectives=analysis.collectives, synchronizations=analysis.synchronizations,
        scalar_references=analysis.scalar_references,
        inherited_context=dict(p1_diagnostics=a.pipeline_analysis.execution.diagnostics,
                               p2_deferred_scopes=a.pipeline_analysis.deferred_scopes),
        interpretation='B analyzes A chains once. All edges have distance zero. Loop boundaries '
                       'are P3 completion assumptions. C partitioning, Program emission and timing have not run.'))
