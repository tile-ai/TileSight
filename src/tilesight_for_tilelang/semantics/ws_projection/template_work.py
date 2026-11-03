"""Bind each source work budget once across exact P2 event fragments."""
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from math import isclose, prod

from .conversion_contracts import SourceWorkAllocation, TemplateWorkProjection, WorkAllocation
from .operation_templates import maps
from .work import DomainBudgetExceeded, intersection_measure, measure, union_terms


_REPAIRED_UPSTREAM_ISSUES = frozenset((
    'work_partition_not_conservative_per_coordinate',
    'allocated_work_not_conserved',
))


def _participant_cell(event):
    """Exact cell and source domain; never use an envelope as proof."""
    cell = getattr(event, 'participants', None)
    whole = getattr(getattr(event, 'source', None), 'operation', None)
    whole = getattr(whole, 'participants', None)
    if (cell is None or whole is None or not cell.exact_membership or
            not whole.exact_membership or cell.frame != whole.frame or
            cell.box is None or whole.box is None or cell.box.empty or whole.box.empty):
        return None
    if len(cell.box.bounds) != len(whole.box.bounds) or any(
            a < lo or b > hi for (a, b), (lo, hi) in zip(cell.box.bounds, whole.box.bounds)):
        return None
    denominator = prod(hi-lo for lo, hi in whole.box.bounds)
    numerator = prod(hi-lo for lo, hi in cell.box.bounds)
    return ((cell.frame, cell.box.bounds), (whole.frame, whole.box.bounds),
            Fraction(numerator, denominator)) if denominator > 0 and numerator > 0 else None


def _participant_intersection(left, right):
    """Intersection volume normalized by their common original source domain."""
    (left_frame,left_bounds),(left_whole,left_whole_bounds),_ = left
    (right_frame,right_bounds),(right_whole,right_whole_bounds),_ = right
    if left_frame != right_frame or left_whole != right_whole or left_whole_bounds != right_whole_bounds:
        return None
    overlap = 1
    for (a,b),(c,d) in zip(left_bounds,right_bounds):
        overlap *= max(0,min(b,d)-max(a,c))
    whole = prod(hi-lo for lo,hi in left_whole_bounds)
    return Fraction(overlap,whole) if whole > 0 else None


def _source_allocations(templates, symbolic_work, event_work, event_records):
    """Allocate a row over coordinate x participant cells and prove conservation."""
    _, event_map, _ = maps(templates)
    dispositions = {row.event_ref:row.disposition for row in templates.dispositions}
    rows = {row.endpoint_ref: row for row in symbolic_work.rows}
    grouped = defaultdict(list)
    for event_ref, record in event_work.items():
        if (record.ownership == 'local' and
                getattr(record, 'domain_status', 'resolved') not in ('empty', 'inactive')):
            grouped[record.endpoint_ref].append((event_ref, record))
    event_shares, source_results, requirements = {}, [], []
    for endpoint_ref in dict.fromkeys((*rows, *grouped)):
        row, members = rows.get(endpoint_ref), grouped.get(endpoint_ref, ())
        source_quantities = row.source_totals if row is not None else ()
        issues = [issue for issue in (row.issues if row is not None else ('ws_workload_row_missing',))
                  if issue not in _REPAIRED_UPSTREAM_ISSUES]
        has_work = bool(source_quantities and any(q.value not in (0, 0.) for q in source_quantities))
        if not members and has_work:
            issues.append('source_work_has_no_active_event')
        terms, counts, cells, weights = {}, {}, {}, {}
        for event_ref, record in members:
            disposition = dispositions.get(event_ref)
            recognized = event_ref in event_map or disposition == 'dependency_only_control'
            if not recognized:
                if has_work:
                    issues.append('source_event_has_no_operation_template')
                continue
            event = event_records.get(event_ref)
            cell = _participant_cell(event) if event is not None else None
            if cell is None:
                issues.append('work_participant_partition_unresolved')
                continue
            try:
                event_terms = union_terms(record.coordinates)
            except DomainBudgetExceeded as error:
                issues.append(str(error))
                continue
            terms[event_ref] = event_terms
            counts[event_ref] = measure(event_terms)
            cells[event_ref] = cell
            weights[event_ref] = cell[2]
        recognized = tuple(event_ref for event_ref, _ in members
                           if event_ref in event_map or dispositions.get(event_ref) == 'dependency_only_control')
        mapped = tuple(event_ref for event_ref in recognized if event_ref in event_map)
        discarded = tuple(event_ref for event_ref in recognized if event_ref not in event_map)
        support = row.ledger_count if row is not None else None
        if not source_quantities:
            source_results.append(SourceWorkAllocation(endpoint_ref,
                next((record.source_work_ref for _, record in members), None), mapped, (),
                source_quantities, (), (), 'zero_work', None, tuple(dict.fromkeys(issues))))
            requirements.extend((endpoint_ref, issue) for issue in dict.fromkeys(issues))
            continue
        if support is None or support < 0:
            issues.append('work_source_invocation_count_unresolved')
        if recognized and (set(recognized) != set(terms) or set(recognized) != set(weights)):
            issues.append('work_partition_facts_incomplete')
        partition_error = None
        if support is not None and set(recognized) == set(terms) == set(weights):
            first = sum(weights[e]*counts[e] for e in recognized)
            intersections = {(a,b):_participant_intersection(cells[a],cells[b])
                             for a in recognized for b in recognized}
            if any(value is None for value in intersections.values()):
                issues.append('work_participant_source_domain_mismatch')
            else:
                second = sum(intersections[a,b]*intersection_measure(terms[a], terms[b])
                             for a in recognized for b in recognized)
                partition_error = second - 2*first + support
                if partition_error:
                    issues.append('work_participant_partition_not_conservative_per_coordinate')
        if any(q.value is None for q in source_quantities):
            issues.append('work_quantity_unresolved')
        if support == 0 and any(q.value not in (0, 0.) for q in source_quantities):
            issues.append('positive_work_without_event')
        issues = tuple(dict.fromkeys(issues))
        operation_shares = defaultdict(Fraction)
        discarded_share = Fraction()
        if not issues and support:
            for event_ref in recognized:
                share = weights[event_ref] * counts[event_ref] / support
                if event_ref in event_map:
                    event_shares[event_ref] = share
                    operation_shares[event_map[event_ref]] += share
                else:
                    discarded_share += share
        elif not issues and support == 0:
            for event_ref in mapped:
                event_shares[event_ref] = Fraction(0)
        scheduled_share = sum(operation_shares.values(), Fraction())
        if not issues and scheduled_share + discarded_share != Fraction(1 if support else 0):
            issues = ('work_source_allocation_not_conserved',)
        allocated = tuple(replace(q, value=(q.value*float(scheduled_share)
            if not issues and q.value is not None else None)) for q in source_quantities)
        discarded_quantities = tuple(replace(q, value=(q.value*float(discarded_share)
            if not issues and q.value is not None else None)) for q in source_quantities)
        shares = tuple((operation_ref, (share.numerator, share.denominator))
                       for operation_ref, share in sorted(operation_shares.items()))
        disposition = ('dependency_only_zero_cost' if discarded_share == 1 else
                       'partially_zero_cost' if discarded_share else 'allocated')
        source_results.append(SourceWorkAllocation(endpoint_ref,
            next((record.source_work_ref for _, record in members), None), mapped, shares,
            source_quantities, allocated,discarded_quantities,disposition,
            (partition_error.numerator,partition_error.denominator)
                if partition_error is not None else None,
            issues))
        requirements.extend((endpoint_ref, issue) for issue in issues)
    return event_shares, tuple(source_results), tuple(requirements)


def bind_template_work(templates, symbolic_work, event_work, event_records, periodic_count):
    operations,event_map,regions = maps(templates)
    by_operation = {}
    for event_ref,operation_ref in event_map.items():
        by_operation.setdefault(operation_ref,[]).append(event_ref)
    result,allocations,requirements,audit = [],[],[],[]
    event_shares,sources,source_requirements = _source_allocations(
        templates,symbolic_work,event_work,event_records)
    requirements.extend(source_requirements)
    source_rows = {row.endpoint_ref:row for row in symbolic_work.rows}
    for operation_ref,operation in operations.items():
        event_refs = tuple(by_operation.get(operation_ref,()))
        rows = [event_work[event_ref] for event_ref in event_refs if event_ref in event_work]
        missing = tuple(event_ref for event_ref in event_refs if event_ref not in event_work)
        if missing:
            requirements.append((operation_ref,'work_event_binding_missing',missing))
        region = regions[operation_ref]
        divisor = periodic_count if region == 'body' else 1
        quantities=[]
        issues=[]
        for index,quantity in enumerate(operation.quantities):
            values=[]
            identities=[]
            for row in rows:
                source = source_rows.get(row.endpoint_ref)
                if source is None or index >= len(source.source_totals):
                    issues.append('work_quantity_shape_mismatch');continue
                value=source.source_totals[index]
                identities.append((value.metric,value.unit,value.basis,value.storage,value.buffer))
                share=event_shares.get(row.event_ref)
                values.append(None if share is None or value.value is None else value.value*float(share))
            expected=(quantity.metric,quantity.unit,quantity.basis,quantity.storage,quantity.buffer)
            if identities and any(identity != expected for identity in identities):
                issues.append('work_quantity_identity_mismatch')
            value = None if not values or any(v is None for v in values) else sum(values)/divisor
            if value is None:
                issues.append('work_quantity_unresolved')
            quantities.append(replace(quantity,value=value))
        bound=replace(operation,quantities=tuple(quantities),issues=tuple(dict.fromkeys((*operation.issues,*issues))))
        result.append(bound)
        allocation=WorkAllocation(operation_ref,event_refs,
            tuple(dict.fromkeys(getattr(row,'source_work_ref',None) for row in rows
                                if getattr(row,'source_work_ref',None) is not None)),region,bound.quantities,
            tuple(dict.fromkeys((*missing,*issues))))
        allocations.append(allocation)
        for index,quantity in enumerate(bound.quantities):
            values=[]
            for row in rows:
                source=source_rows.get(row.endpoint_ref)
                share=event_shares.get(row.event_ref)
                values.append(None if source is None or share is None or index >= len(source.source_totals)
                    or source.source_totals[index].value is None else
                    source.source_totals[index].value*float(share))
            total=None if not values or any(v is None for v in values) else sum(values)
            represented=None if quantity.value is None else quantity.value*divisor
            conserved=(total is not None and represented is not None and
                       isclose(total,represented,rel_tol=1e-9,abs_tol=1e-9))
            audit.append((operation_ref,index,total,represented,conserved))
            if total is not None and represented is not None and not conserved:
                requirements.append((operation_ref,'work_quantity_not_conserved',index))
        for issue in dict.fromkeys(issues):
            requirements.append((operation_ref,issue))
    return TemplateWorkProjection(tuple(result),tuple(allocations),sources,
        tuple(dict.fromkeys(requirements)),tuple(audit))
