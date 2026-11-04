"""P3 finalization is the last consumer of upstream semantic products."""
from dataclasses import replace
from .contracts import ProgramTable, Operation, Dependency
from .structure import finalize_structure


def finalize_program(composition, work_rows, operand_rows, launch, *, ledger=(), launch_issues=()):
    outer_counts = {}
    for loop in composition.layout.loops.values():
        if not loop.p2_scope_ref:
            domain = loop.resolved_domain or loop.effective_domain or loop.source_domain
            outer_counts[loop.loop_id] = domain.get('numeric_extent') if isinstance(domain, dict) else getattr(domain, 'numeric_extent', None)
    table = finalize_structure(composition, launch=launch, outer_trip_counts=outer_counts)
    table = replace(table, requirements=table.requirements + tuple(launch_issues))
    expected = {i for p in table.pipelines for i in p.operations}
    bound_rows = tuple(o for p in composition.layout.pipeline_output.plans for o in p.operations)
    bound_operations = {o.instance_id:o for o in bound_rows}
    if len(bound_operations) != len(bound_rows) or bound_operations.keys() - expected:
        raise ValueError('duplicate or unowned bound operation')
    ordinary = expected - bound_operations.keys()
    def index(rows):
        values = {r.instance_id: r for r in rows}
        if len(values) != len(rows):
            raise ValueError('duplicate instance in projected product')
        if ordinary - values.keys():
            raise ValueError('projected product missing composed instances')
        return values
    work, operands = index(work_rows), index(operand_rows)
    if bound_operations.keys() & (work.keys() | operands.keys()):
        raise ValueError('operation has both bound and projected cost owners')
    rows = []
    for identity in sorted(expected):
        if identity in bound_operations:
            rows.append(bound_operations[identity])
            continue
        w, o = work[identity], operands[identity]
        if w.source_id != o.source_id:
            raise ValueError('projected work/operand source identity mismatch')
        rows.append(Operation(identity, w.source_id, o.actor, w.family, w.name, o.dtype,
            w.quantities, o.accesses, w.multiplicity,
            w.attributes + ((('compute_dtype', o.compute_dtype),('input_dtype',o.input_dtype)) if o.compute_dtype else ()), issues=w.issues))
    # Workload's value-reuse decisions are already resolved to P1 instances.
    # Joining these completion links does not rediscover expression semantics.
    pipelines = []
    for pipeline in table.pipelines:
        members = set(pipeline.operations)
        edges = list(pipeline.dependencies)
        for identity in pipeline.operations:
            if identity in bound_operations:
                continue
            source = dict(work[identity].attributes).get('reuse_instance')
            if source is not None:
                if source not in members:
                    raise ValueError('reused value lies outside its expression pipeline')
                edges.append(Dependency(source, 'done', identity, 'start', 0))
        pipelines.append(replace(pipeline, dependencies=tuple(dict.fromkeys(edges))))
    draft = replace(table, operations=tuple(rows), pipelines=tuple(pipelines), ledger=table.ledger + ledger)
    detached_draft = ProgramTable.from_payload(draft.payload())
    from .validation import validate_table
    validate_table(detached_draft)
    from .normalize import normalize_program
    normalized = normalize_program(detached_draft)
    if normalized.table is None:
        return ProgramTable.from_payload(normalized.draft.payload())
    from .contracts import AnalyzableProgramTable
    return AnalyzableProgramTable.from_payload(normalized.table.payload())
