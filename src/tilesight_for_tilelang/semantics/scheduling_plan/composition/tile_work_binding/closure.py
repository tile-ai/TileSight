"""Package a tile-work side table without reopening semantic work."""
from dataclasses import replace

from ..program_table.contracts import AnalyzableProgramTable, ProgramTable
from .contracts import validate_binding


def close_program(draft, binding):
    if not isinstance(draft, ProgramTable):
        raise TypeError('tile-work closure requires ProgramDraftTable')
    if binding.input_digest != draft.digest:
        raise ValueError('tile-work binding belongs to a different normalized draft')
    validate_binding(binding, draft.operations)
    requirements = list(draft.requirements)

    def inspect(region):
        if region.kind == 'deferred':
            requirements.append((region.region_id, 'program_region_deferred'))
        if region.kind == 'loop' and (type(region.trip_count) is not int or region.trip_count <= 0):
            requirements.append((region.region_id, 'program_loop_trip_count_unresolved'))
        for child in region.children:
            inspect(child)

    inspect(draft.root)
    if not draft.operations:
        requirements.append((draft.root.region_id, 'program_body_empty'))
    if draft.launch is None:
        requirements.append(('launch', 'launch_missing'))
    elif (type(draft.launch.threads) is not int or draft.launch.threads <= 0 or
          any(type(extent) is not int or extent <= 0 for _, extent in draft.launch.grid)):
        requirements.append(('launch', 'launch_fields_unresolved'))
    for requirement in binding.requirements:
        requirements.append(requirement.record)
        requirements.extend((requirement.instance_id, reason)
                            for reason in requirement.missing_fields)
    requirements = tuple(dict.fromkeys(requirements))
    assumptions = tuple(dict.fromkeys(draft.assumptions + binding.assumptions))
    ledger = draft.ledger + tuple(
        ('tile_work', row.instance_id, row.workload_ref, row.rule, row.scale, row.assumptions)
        for row in binding.ledger)
    prepared = replace(draft, requirements=requirements, assumptions=assumptions, ledger=ledger)
    if requirements:
        return ProgramTable.from_payload(prepared.payload())
    closed = AnalyzableProgramTable(prepared.input_identity, prepared.root, prepared.pipelines,
        binding.operations, prepared.launch, binding.policy, assumptions, ledger)
    from ..program_table.validation import validate_analyzable_table
    validate_analyzable_table(closed)
    return AnalyzableProgramTable.from_payload(closed.payload())
