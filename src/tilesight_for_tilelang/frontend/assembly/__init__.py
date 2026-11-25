"""S7: common S6 Regions to the established detached Program/analyze path."""
from math import prod

from ...semantics.model_facts import Launch
from ...semantics.scheduling_plan.composition.program_table.contracts import ProgramTable
from .structure import translate, integer
from .operations import bind


def launch_facts(module):
    from tilelang import tvm
    scenario = module.scenarios.get('scenario:0', {})
    grid = tuple((a['tag'].replace('blockIdx.', 'b'), integer(a['extent']))
                 for a in scenario.get('launch_domains', ()))
    threads = {}
    for context in module.contexts.values():
        for axis in context.axes:
            if axis['kind'] == 'physical_thread':
                threads.setdefault(axis['axis_id'], integer(axis['extent']))
    count = prod(threads.values()) if all(n is not None for n in threads.values()) else None
    shared = 0
    for declaration in module.storages.values():
        if not declaration['scope'].startswith('shared'):
            continue
        shape = [int(x) if type(x).__name__ == 'IntImm' or type(x) is int else None for x in declaration['shape']]
        if any(x is None for x in shape):
            shared = None; break
        shared += prod(shape) * int(tvm.DataType(declaration['dtype']).bits)//8
    return Launch('kernel', grid, count, shared)


def build_draft(module):
    """No preparation/WS access; S1-S5 are referenced immutable fact tables."""
    plan = module.dependency_plan
    if plan is None:
        raise ValueError('S7 requires an S6 dependency plan')
    structure = translate(plan.structure, plan.regions)
    requirements, operations, ledger = list(structure.requirements), [], []
    from .work import IntegralCache
    integrals = IntegralCache(module)
    for eid, rid in structure.event_regions.items():
        event = plan.regions[rid].events[eid]
        operation, pending = bind(module, event, structure.enclosing_axes[eid], integrals=integrals)
        operations.append(operation); requirements.extend(pending)
        ledger.append(('source', eid, event.source_operation_ref, event.work_profile_refs))
        consumption = dict(operation.attributes).get('work_component_consumption')
        if consumption is not None:
            ledger.append(('work_components', eid, consumption))
    # S6 proves occurrence-aware placement. S7 checks reference completeness,
    # never matches queue actions or reinterprets iteration coordinates.
    coverage = {row['link_index']: row['disposition']
                for row in plan.async_protocol.get('assembly_coverage', ())}
    for index, link in enumerate(plan.async_protocol.get('links', ())):
        disposition = coverage.get(index)
        if disposition not in ('region_constraint', 'sequential_region_completion', 'serial_iteration_completion'):
            requirements.append((link['target']['event'], 'assembly_async_link_not_closed'))
        ledger.append(('async_link', index, disposition))
    assumptions = [(ref, selection['policy']) for ref, selection in module.selections.items()
                   if selection.get('certainty') == 'modeled']
    assumptions.extend((ref, assumption) for ref, scenario in module.scenarios.items()
                       for assumption in scenario.get('approximations', ()))
    assumptions.extend((ref, model['policy'])
                       for ref, model in plan.policy.get('loop_count_models', {}).items())
    for rid in dict.fromkeys(structure.event_regions.values()):
        assumptions.extend((rid, reason) for reason in plan.regions[rid].assumptions)
    table = ProgramTable(module.source_digest, structure.root, structure.pipelines, tuple(operations),
                         launch_facts(module), tuple(dict.fromkeys(requirements)), tuple(ledger),
                         assumptions=tuple(dict.fromkeys(assumptions)))
    from ...semantics.scheduling_plan.composition.program_table.validation import validate_table
    detached = ProgramTable.from_payload(table.payload())
    validate_table(detached)
    return detached


def assemble(module):
    from ...semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    return normalize_program(build_draft(module))


def analyze(module, ts, arch, *, residency=1, schedule_backend='tilesight', timeline_options=None):
    """The same public backend entry is used for ordinary and WS Regions."""
    result = assemble(module)
    if result.table is None:
        return result, None
    from ...semantics.program_binding.analysis import analyze_table
    from ..coarse import enabled
    if enabled(module):
        schedule_backend = 'event_timeline'
    return result, analyze_table(result.table, ts, arch, residency=residency,
                                schedule_backend=schedule_backend, timeline_options=timeline_options)
