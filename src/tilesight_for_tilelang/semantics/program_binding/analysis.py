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


def analyze_table(table, ts, arch, *, residency=1):
    from ...backend import options
    from ..scheduling_plan.composition.program_table.contracts import AnalyzableProgramTable
    from ..scheduling_plan.composition.program_table.validation import validate_analyzable_table
    if not isinstance(table, AnalyzableProgramTable):
        raise TypeError('analyze_table requires a closed AnalyzableProgramTable')
    validate_analyzable_table(table)
    index = build_binding_index(table)
    primitives = emit_operations(table, ts.sight, index)
    result = BoundAnalysis(table.digest, residency=residency,
        assumptions=table.assumptions + (('launch', 'fixed_residency:' + str(residency)),
            ('launch', 'capacity_and_occupancy_not_analyzed; device_shared_bytes_retained_in_table'),))
    regions = emit_regions(table, ts.sight, primitives.operations, index)
    result.operation_ids, result.region_ids = regions.operation_ids, regions.region_ids
    if regions.body is None:
        raise ValueError('closed program has no executable body')
    facts = table.launch
    launch = ts.sight.Launch(name=facts.name, body=regions.body,
        work_axes=tuple(ts.sight.WorkAxis(k, v) for k, v in facts.grid), threads=facts.threads, residency=residency)
    result.program = ts.sight.Program(name='staged_kernel', launches=(launch,))
    settings = _with_cuda_integer_throughput(options(ts))
    if table.policy.missing_traffic_policy is not None:
        settings = replace(settings, missing_traffic_policy=table.policy.missing_traffic_policy)
    result.result = ts.sight.analyze(result.program, arch, options=settings)
    return result


def reanalyze_bound(table, baseline, ts, arch, context, *, residency=1):
    """Re-evaluate the identical public Program; do not emit or parse it again."""
    if baseline.table_digest != table.digest or baseline.program is None or baseline.result is None:
        raise ValueError('joint analysis requires the matching completed baseline')
    from ...backend import options
    settings = _with_cuda_integer_throughput(options(ts))
    if table.policy.missing_traffic_policy is not None:
        settings = replace(settings, missing_traffic_policy=table.policy.missing_traffic_policy)
    result = ts.sight.analyze(baseline.program, arch, options=settings, context=context)
    return replace(baseline, result=result, residency=residency,
        assumptions=tuple(a for a in baseline.assumptions
                          if a[0] != 'launch' or not a[1].startswith('fixed_residency:')) +
                    (('launch', 'joint_context_residency:' + str(residency)),))
