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
    def index(rows):
        values = {r.instance_id: r for r in rows}
        if len(values) != len(rows):
            raise ValueError('duplicate instance in projected product')
        if expected - values.keys():
            raise ValueError('projected product missing composed instances')
        return values
    work, operands = index(work_rows), index(operand_rows)
    rows = []
    for identity in sorted(expected):
        w, o = work[identity], operands[identity]
        if w.source_id != o.source_id:
            raise ValueError('projected work/operand source identity mismatch')
        rows.append(Operation(identity, w.source_id, o.actor, w.family, w.name, o.dtype,
            w.quantities, o.accesses, w.multiplicity, w.attributes, issues=w.issues))
    # Workload's value-reuse decisions are already resolved to P1 instances.
    # Joining these completion links does not rediscover expression semantics.
    pipelines = []
    for pipeline in table.pipelines:
        members = set(pipeline.operations)
        edges = list(pipeline.dependencies)
        for identity in pipeline.operations:
            source = dict(work[identity].attributes).get('reuse_instance')
            if source is not None:
                if source not in members:
                    raise ValueError('reused value lies outside its expression pipeline')
                edges.append(Dependency(source, 'done', identity, 'start', 0))
        pipelines.append(replace(pipeline, dependencies=tuple(dict.fromkeys(edges))))
    detached = ProgramTable.from_payload(replace(table, operations=tuple(rows), pipelines=tuple(pipelines), ledger=table.ledger + ledger).payload())
    from .validation import validate_table
    validate_table(detached)
    return detached
