"""S7: common S6 Regions to the established detached Program/analyze path."""

from ...semantics.model_facts import Launch
from ...semantics.scheduling_plan.composition.program_table.contracts import ProgramTable
from .structure import translate, integer
from .operations import bind


def launch_facts(module):
    from .resources import launch_resources
    scenario = module.scenarios.get('scenario:0', {})
    grid = tuple((a['tag'].replace('blockIdx.', 'b'), integer(a['extent']))
                 for a in scenario.get('launch_domains', ()))
    resources = launch_resources(module)
    return Launch('kernel', grid, resources.threads_per_cta,
                  resources.declared_shared_bytes, resources=resources)


def build_draft(module, *, compiler_cost=None):
    """Translate only sealed S6 operation/work facts and immutable launch facts."""
    plan = module.dependency_plan
    if plan is None:
        raise ValueError('S7 requires an S6 dependency plan')
    if plan.model is None:
        raise ValueError('S7 requires sealed S6 model facts')
    structure = translate(plan.structure, plan.regions, layout=plan.model.layout)
    requirements, operations, ledger = list(structure.requirements), [], []
    for eid, rid in structure.event_regions.items():
        event = plan.regions[rid].events[eid]
        operation, pending = bind(plan.model, event, structure.enclosing_axes[eid])
        if compiler_cost is not None:
            from ..compiler_cost import apply
            if eid in compiler_cost.changes:
                ledger.append(('nvcc_semantic_work', eid, tuple(
                    (q.metric, q.value) for q in operation.quantities)))
            operation = apply(operation, compiler_cost)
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
    if compiler_cost is not None:
        import json
        ledger.append(('nvcc_inference', json.dumps(compiler_cost.report(), sort_keys=True)))
        if compiler_cost.changes:
            assumptions.append(('compiler_cost', 'nvcc-cost/v1:statement-local inference; compiler choice assumed'))
    table = ProgramTable(module.source_digest, structure.root, structure.pipelines, tuple(operations),
                         launch_facts(module), tuple(dict.fromkeys(requirements)), tuple(ledger),
                         assumptions=tuple(dict.fromkeys(assumptions)))
    from ...semantics.scheduling_plan.composition.program_table.validation import validate_table
    detached = ProgramTable.from_payload(table.payload())
    validate_table(detached)
    return detached


def assemble(module, *, compiler_cost=None):
    from ...semantics.scheduling_plan.composition.program_table.normalize import normalize_program
    return normalize_program(build_draft(module, compiler_cost=compiler_cost))


def analyze(module, ts, arch, *, residency=None, schedule_backend='tilesight', timeline_options=None):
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
