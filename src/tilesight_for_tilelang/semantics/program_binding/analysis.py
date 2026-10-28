"""Official Program/analyze boundary: consumes only the detached P3 table."""
from dataclasses import dataclass
from .operations import bind_operations
from .regions import bind_regions


@dataclass
class BoundAnalysis:
    table_digest: str
    program: object = None
    result: object = None
    requirements: tuple = ()
    assumptions: tuple = ()
    operation_ids: object = None
    region_ids: object = None


def analyze_table(table, ts, arch, *, residency=1):
    from ...backend import options
    from dataclasses import replace
    from ..scheduling_plan.composition.program_table.validation import validate_table
    validate_table(table)
    primitives = bind_operations(table, ts.sight)
    result = BoundAnalysis(table.digest, requirements=table.requirements + primitives.requirements,
        assumptions=primitives.assumptions + (('launch', 'fixed_residency:' + str(residency)),
            ('launch', 'capacity_and_occupancy_not_analyzed; device_shared_bytes_retained_in_table'),))
    if result.requirements:
        return result
    regions = bind_regions(table, ts.sight, primitives.operations)
    result.operation_ids, result.region_ids = regions.operation_ids, regions.region_ids
    if regions.requirements:
        result.requirements = regions.requirements
        return result
    if table.launch is None or regions.body is None:
        result.requirements = (('launch', 'launch_or_executable_body_missing'),)
        return result
    facts = table.launch
    launch = ts.sight.Launch(name=facts.name, body=regions.body,
        work_axes=tuple(ts.sight.WorkAxis(k, v) for k, v in facts.grid), threads=facts.threads, residency=residency)
    result.program = ts.sight.Program(name='staged_kernel', launches=(launch,))
    settings = options(ts)
    if any('bytes_only_assume_miss' in reason for _, reason in primitives.assumptions):
        settings = replace(settings, missing_traffic_policy='assume_miss')
    result.result = ts.sight.analyze(result.program, arch, options=settings)
    return result
