"""Official Program/analyze boundary: consumes only the detached P3 table."""
from dataclasses import dataclass, replace
from .operations import emit_operations
from .regions import build_binding_index, emit_regions


def _with_cuda_integer_throughput(settings):
    """Add only width-derived CUDA integer aliases to the public backend policy."""
    from tilesight.modeling.ops import ThroughputFallbackPolicy
    current = settings.throughput_fallback
    aliases = dict(current.dtype_aliases)
    aliases.update((dtype, 'int32') for dtype in ('bool', 'int8', 'uint8', 'int16', 'int64'))
    policy = ThroughputFallbackPolicy(
        dtype_aliases=tuple(aliases.items()),
        explicit_capacities=current.explicit_capacities,
        allow_dtype_agnostic_sfu=current.allow_dtype_agnostic_sfu)
    return replace(settings, throughput_fallback=policy)


@dataclass
class BoundAnalysis:
    table_digest: str
    program: object = None
    result: object = None
    requirements: tuple = ()
    assumptions: tuple = ()
    operation_ids: object = None
    region_ids: object = None
    residency: int = 1
    schedule_backend: str = 'tilesight'
    timeline_options: object = None
    timelines: tuple = ()
    residency_decision: object = None
    cluster_accounting: object = None


def analyze_table(table, ts, arch, *, residency=None, schedule_backend='tilesight', timeline_options=None):
    from ...backend import options
    from ..scheduling_plan.composition.program_table.contracts import AnalyzableProgramTable
    from ..scheduling_plan.composition.program_table.validation import validate_analyzable_table
    if not isinstance(table, AnalyzableProgramTable):
        raise TypeError('analyze_table requires a closed AnalyzableProgramTable')
    validate_analyzable_table(table)
    from .residency import target_resources, estimate
    # Old detached tables have no allocation inventory: retain their old target
    # and report the residency-one fallback instead of assuming zero storage.
    if table.launch.resources is not None:
        arch, limits = target_resources(arch)
    else:
        limits = None
    from .cluster import plan, apply, POLICY
    cluster = plan(table.launch)
    decision = estimate(table.launch.resources, limits, 1 if cluster else residency)
    if cluster:
        decision = replace(decision, mode='cluster_counting_fixed_one',
            assumptions=decision.assumptions + cluster['assumptions']
            + (('cluster_residency_override_ignored',) if residency not in (None, 1) else ()))
    residency = decision.resident_ctas_per_sm
    index = build_binding_index(table)
    primitives = emit_operations(table, ts.sight, index, arch=arch)
    result = BoundAnalysis(table.digest, residency=residency, residency_decision=decision,
        schedule_backend=schedule_backend,
        timeline_options=dict(timeline_options) if timeline_options is not None else None,
        cluster_accounting=cluster,
        assumptions=table.assumptions + primitives.assumptions + (('launch', decision.mode + '_residency:' + str(residency)),)
        + tuple(('launch', a) for a in (cluster['assumptions'] if cluster else ())))
    regions = emit_regions(table, ts.sight, primitives.operations, index)
    result.operation_ids, result.region_ids = regions.operation_ids, regions.region_ids
    if regions.body is None:
        raise ValueError('closed program has no executable body')
    facts = table.launch
    launch = ts.sight.Launch(name=facts.name, body=regions.body,
        work_axes=tuple(ts.sight.WorkAxis(k, v) for k, v in facts.grid), threads=facts.threads, residency=residency,
        **(dict(grid=cluster['physical_grid'], metadata=(('cluster_counting_policy', POLICY),
            ('physical_cluster_dims', cluster['cluster_dims']), ('temporal_scope', 'representative_cta')))
           if cluster else {}))
    result.program = ts.sight.Program(name='staged_kernel', launches=(launch,))
    settings = _with_cuda_integer_throughput(options(ts))
    if table.policy.missing_traffic_policy is not None:
        settings = replace(settings, missing_traffic_policy=table.policy.missing_traffic_policy)
    from .shared_service import context_with_shared_service
    context = context_with_shared_service(result.program)
    if schedule_backend == 'tilesight' and not timeline_options:
        result.result = ts.sight.analyze(result.program, arch, options=settings, context=context)
    else:
        from ...scheduling.tilesight_adapter import analyze
        result.result, result.timelines = analyze(result.program, ts, arch, options=settings,
            context=context, schedule_backend=schedule_backend, timeline_options=timeline_options)
    result.result = apply(result.result, facts.name, cluster)
    return result


def reanalyze_bound(table, baseline, ts, arch, context, *, residency=None):
    """Re-evaluate the identical public Program; do not emit or parse it again."""
    if baseline.table_digest != table.digest or baseline.program is None or baseline.result is None:
        raise ValueError('joint analysis requires the matching completed baseline')
    from ...backend import options
    from .residency import target_resources
    if table.launch.resources is not None:
        arch, _ = target_resources(arch)
    if residency is None:
        residency = baseline.residency
    if baseline.cluster_accounting and residency != 1:
        raise ValueError('cluster counting keeps residency one')
    from .shared_service import context_with_shared_service
    context = context_with_shared_service(baseline.program, context)
    settings = _with_cuda_integer_throughput(options(ts))
    if table.policy.missing_traffic_policy is not None:
        settings = replace(settings, missing_traffic_policy=table.policy.missing_traffic_policy)
    if baseline.schedule_backend == 'tilesight' and not baseline.timeline_options:
        result, timelines = ts.sight.analyze(baseline.program, arch, options=settings, context=context), ()
    else:
        from ...scheduling.tilesight_adapter import analyze
        result, timelines = analyze(baseline.program, ts, arch, options=settings, context=context,
            schedule_backend=baseline.schedule_backend, timeline_options=baseline.timeline_options)
    from .cluster import apply
    result = apply(result, table.launch.name, baseline.cluster_accounting)
    return replace(baseline, result=result, timelines=timelines, residency=residency,
        assumptions=tuple(a for a in baseline.assumptions
                          if a[0] != 'launch' or not a[1].startswith('fixed_residency:')) +
                    (('launch', 'joint_context_residency:' + str(residency)),))
