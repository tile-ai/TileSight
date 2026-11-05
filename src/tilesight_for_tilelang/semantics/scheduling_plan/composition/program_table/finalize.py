"""Build the detached semantic draft and orchestrate its closing passes."""
from dataclasses import replace
from math import prod
from .contracts import ProgramTable, Operation
from ....model_facts import ParticipantCountFact
from .structure import finalize_structure


def _participant_fact(domain, launch, source='p3'):
    """Detach the P3-B participant domain without reinterpreting predicates."""
    if domain is None:
        return ParticipantCountFact('unresolved', None,
                                    reasons=('p3_participant_domain_missing',), source=source)
    frame = tuple(getattr(domain, 'frame', ()))
    box = getattr(domain, 'box', None)
    bounds = tuple(getattr(box, 'bounds', ())) if box is not None else ()
    reasons = tuple(getattr(domain, 'reasons', ()))
    if not getattr(domain, 'exact_membership', False) or not bounds:
        estimate = getattr(domain, 'workload_count_estimate', None)
        if (getattr(domain, 'reliable', False) and not getattr(domain, 'empty', False) and
                type(estimate) is int and estimate > 0):
            return ParticipantCountFact('assumed_equality', estimate, frame, bounds,
                tuple(domain.workload_count_assumptions), source)
        return ParticipantCountFact('unresolved', None, frame, bounds,
                                    reasons or ('participant_membership_unresolved',), source)
    count = prod(hi - lo for lo, hi in bounds)
    status = 'all_threads' if getattr(domain, 'all_threads', False) else 'exact_subset'
    if status == 'all_threads' and launch is not None and launch.threads is not None:
        if count != launch.threads:
            return ParticipantCountFact('unresolved', None, frame, bounds,
                (*reasons, 'participant_launch_count_mismatch'), source)
    return ParticipantCountFact(status, count, frame, bounds, reasons, source)


def _p3_participants(composition):
    rows = {}
    for record in composition.participants:
        identity = record.instance_id
        fact = (record.domain, record.source)
        if identity in rows and rows[identity] != fact:
            raise ValueError('conflicting P3 participant domains')
        rows[identity] = fact
    return rows


def build_program_draft(composition, work_rows, operand_rows, launch, *, ledger=(), launch_issues=()):
    """Join P3 identities with detached work/operands without primitive lowering."""
    outer_counts = {}
    for loop in composition.layout.loops.values():
        if not loop.p2_scope_ref:
            domain = loop.resolved_domain or loop.effective_domain or loop.source_domain
            outer_counts[loop.loop_id] = domain.get('numeric_extent') if isinstance(domain, dict) else getattr(domain, 'numeric_extent', None)
    table = finalize_structure(composition, launch=launch, outer_trip_counts=outer_counts)
    table = replace(table, requirements=table.requirements + tuple(launch_issues))
    expected = {i for p in table.pipelines for i in p.operations}
    bound_rows = tuple(o for p in composition.layout.pipeline_output.plans for o in p.operations)
    not_applicable = ParticipantCountFact('not_applicable', None, source='upstream_closed')
    bound_operations = {o.instance_id:replace(o, participant_count=(
        o.participant_count or not_applicable)) for o in bound_rows}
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
    participant_domains = _p3_participants(composition)
    missing_participants = ordinary - participant_domains.keys()
    if missing_participants:
        raise ValueError('P3 participant product missing composed instances: ' +
                         ','.join(sorted(missing_participants)[:8]))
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
            w.attributes + ((('compute_dtype', o.compute_dtype),('input_dtype',o.input_dtype)) if o.compute_dtype else ()),
            disposition=w.disposition, issues=w.issues, participant_count=_participant_fact(
                participant_domains[identity][0], launch, participant_domains[identity][1])))
    draft = replace(table, operations=tuple(rows), ledger=table.ledger + ledger)
    detached_draft = ProgramTable.from_payload(draft.payload())
    from .validation import validate_table
    validate_table(detached_draft)
    return detached_draft


def finalize_program(composition, work_rows, operand_rows, launch, *, ledger=(), launch_issues=()):
    """Compatibility entry using the same production graph/work/closure passes."""
    draft = build_program_draft(composition, work_rows, operand_rows, launch,
                                ledger=ledger, launch_issues=launch_issues)
    from ..operation_graph import normalize_operation_graph
    prepared, _ = normalize_operation_graph(draft)
    from ..tile_work_binding import bind_tile_work, close_program
    return close_program(prepared, bind_tile_work(prepared))
