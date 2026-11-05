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


def _issue_code(issue):
    if isinstance(issue, str):
        return issue
    if isinstance(issue, tuple):
        return next((value for value in reversed(issue) if isinstance(value, str)), str(issue))
    return str(issue)


def _quantity_identity(quantity):
    return (quantity.metric, quantity.unit, quantity.basis, quantity.storage, quantity.buffer)


def _quantities_conserved(source, allocated, discarded):
    if not (len(source) == len(allocated) == len(discarded)):
        return False
    for original, scheduled, removed in zip(source, allocated, discarded):
        if _quantity_identity(original) != _quantity_identity(scheduled) or _quantity_identity(original) != _quantity_identity(removed):
            return False
        if original.value is None or scheduled.value is None or removed.value is None:
            return False
        if not isclose(original.value, scheduled.value + removed.value, rel_tol=1e-9, abs_tol=1e-9):
            return False
    return True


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
    event_shares, source_results, requirements, repair_audit = {}, [], [], []
    for endpoint_ref in dict.fromkeys((*rows, *grouped)):
        row, members = rows.get(endpoint_ref), grouped.get(endpoint_ref, ())
        source_quantities = row.source_totals if row is not None else ()
        raw_issues = tuple(dict.fromkeys((row.issues if row is not None else ('ws_workload_row_missing',)) +
            tuple(issue for _, record in members for issue in getattr(record, 'issues', ()))))
        repairable = tuple(issue for issue in raw_issues if _issue_code(issue) in _REPAIRED_UPSTREAM_ISSUES)
        issues = [issue for issue in raw_issues if _issue_code(issue) not in _REPAIRED_UPSTREAM_ISSUES]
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
            allocation = SourceWorkAllocation(endpoint_ref,
                next((record.source_work_ref for _, record in members), None), mapped, (),
                source_quantities, (), (), 'zero_work', None, tuple(dict.fromkeys(issues)))
            source_results.append(allocation)
            for issue in repairable:
                repaired = not allocation.issues
                repair_audit.append(('upstream_issue_repair', endpoint_ref, _issue_code(issue),
                                     'template_source_reallocation', repaired))
                if not repaired:
                    issues.append(issue)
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
        allocation = SourceWorkAllocation(endpoint_ref,
            next((record.source_work_ref for _, record in members), None), mapped, shares,
            source_quantities, allocated,discarded_quantities,disposition,
            (partition_error.numerator,partition_error.denominator)
                if partition_error is not None else None,
            issues)
        source_results.append(allocation)
        repair_succeeded = not issues and _quantities_conserved(
            source_quantities, allocated, discarded_quantities)
        for issue in repairable:
            repair_audit.append(('upstream_issue_repair', endpoint_ref, _issue_code(issue),
                                 'template_source_reallocation', repair_succeeded))
            if not repair_succeeded:
                requirements.append((endpoint_ref, issue))
        requirements.extend((endpoint_ref, issue) for issue in issues)
    return event_shares, tuple(source_results), tuple(requirements), tuple(repair_audit)


def _reconcile_symbolic_issues(symbolic_work, sources, repair_audit):
    """Account for every cause of SymbolicWork.partial before retiring its gate."""
    requirements, audit = [], list(repair_audit)
    repaired = {(row[1], row[2]) for row in repair_audit if row[-1]}

    def record(location, issue):
        code = _issue_code(issue)
        if code in _REPAIRED_UPSTREAM_ISSUES and (location, code) in repaired:
            return
        requirements.append((location, code))

    concrete = False
    for issue in getattr(symbolic_work, 'issues', ()):
        concrete = True
        record(symbolic_work.scope_id, issue)
    for issue in getattr(symbolic_work, 'upstream_issues', ()):
        concrete = True
        record(symbolic_work.scope_id, issue)
    for event in getattr(symbolic_work, 'events', ()):
        for issue in getattr(event, 'issues', ()):
            concrete = True
            record(event.endpoint_ref, issue)
    for row in getattr(symbolic_work, 'rows', ()):
        for issue in getattr(row, 'issues', ()):
            concrete = True
            record(row.endpoint_ref, issue)
    for source in sources:
        for issue in source.issues:
            concrete = True
            record(source.endpoint_ref, issue)
    if getattr(symbolic_work, 'upstream_status', 'complete') != 'complete':
        if concrete:
            audit.append(('upstream_status_reconciled', symbolic_work.scope_id,
                          not bool(requirements)))
        else:
            requirements.append((symbolic_work.scope_id, 'upstream_symbolic_work_partial'))
    return tuple(dict.fromkeys(requirements)), tuple(audit)


def _phase_matches_region(phase, region):
    expected = {
        'body': 'body',
        'prefix': 'pre',
        'setup': 'pre',
        'loop_header': 'pre',
        'suffix': 'post',
        'final': 'post',
        'finalization': 'post',
    }
    return expected.get(phase) == region


def _apply_average_work(projection, binding, regions, periodic_count):
    """Replace template numbers atomically; semantic identities stay unchanged."""
    if binding is None:
        return projection
    average = binding.average
    audit = list(projection.audit)
    if not average.enabled:
        requirements = tuple(dict.fromkeys((*projection.requirements,
            *((binding.scope_id, _issue_code(issue)) for issue in (*binding.issues, *average.issues)))))
        audit.append(('average_replacement', 'not_applicable'))
        return replace(projection, requirements=requirements, audit=tuple(audit))

    requirements = list(projection.requirements)
    requirements.extend((binding.scope_id, _issue_code(issue)) for issue in binding.issues)
    requirements.extend((binding.scope_id, _issue_code(issue)) for issue in average.issues)
    averages = {row.operation_ref: row for row in average.operations}
    links = {row.operation_ref: row for row in binding.links}
    if len(averages) != len(average.operations) or len(links) != len(binding.links):
        requirements.append((binding.scope_id, 'average_replacement_identity_duplicate'))
    sources = {row.endpoint_ref: row for row in projection.sources}
    operations = {row.instance_id: row for row in projection.operations}
    claims = {}
    contributions = defaultdict(lambda: defaultdict(float))
    discarded = defaultdict(float)
    averaged_sources = {}
    source_owners = {}

    for operation_ref, mean in averages.items():
        link = links.get(operation_ref)
        if mean.issues:
            requirements.extend((operation_ref, _issue_code(issue)) for issue in mean.issues)
        if link is None:
            requirements.append((operation_ref, 'average_work_link_missing'))
            continue
        owner_domain = tuple(dict.fromkeys(link.owner_task_coordinates))
        if len(owner_domain) != mean.owner_tasks or mean.owner_tasks <= 0:
            requirements.append((operation_ref, 'average_owner_domain_mismatch'))
            continue
        target_endpoints = set()
        for target in link.targets:
            if target.endpoint_ref in target_endpoints:
                requirements.append((operation_ref, 'average_endpoint_task_ambiguous'))
                continue
            target_endpoints.add(target.endpoint_ref)
            if target.owner_task_coordinates not in owner_domain or target.task_weight != (1, 1):
                requirements.append((operation_ref, 'average_owner_task_provenance_invalid'))
                continue
            source = sources.get(target.endpoint_ref)
            if source is None:
                requirements.append((operation_ref, target.endpoint_ref, 'average_source_allocation_missing'))
                continue
            if source.issues:
                requirements.append((operation_ref, target.endpoint_ref,
                                     'average_source_allocation_partial'))
                continue
            if not set(source.event_refs).issubset(target.event_refs):
                requirements.append((operation_ref, target.endpoint_ref,
                                     'average_event_mapping_mismatch'))
                continue
            previous = source_owners.setdefault(target.endpoint_ref, operation_ref)
            if previous != operation_ref:
                requirements.append((target.endpoint_ref, 'average_source_claim_conflict'))
                continue
            if len(source.source_quantities) != len(mean.quantities) or any(
                    _quantity_identity(a) != _quantity_identity(b)
                    for a, b in zip(source.source_quantities, mean.quantities)):
                requirements.append((operation_ref, target.endpoint_ref,
                                     'average_work_quantity_schema_mismatch'))
                continue
            denominator = mean.owner_tasks
            averaged_sources[target.endpoint_ref] = replace(source,
                source_quantities=tuple(replace(q, value=None if q.value is None else q.value/denominator)
                                        for q in source.source_quantities),
                allocated_quantities=tuple(replace(q, value=None if q.value is None else q.value/denominator)
                                           for q in source.allocated_quantities),
                discarded_quantities=tuple(replace(q, value=None if q.value is None else q.value/denominator)
                                           for q in source.discarded_quantities))
            for template_ref, fraction in source.operation_shares:
                template = operations.get(template_ref)
                region = regions.get(template_ref)
                if template is None or region is None:
                    requirements.append((operation_ref, template_ref,
                                         'average_template_target_missing'))
                    continue
                if not _phase_matches_region(target.phase, region):
                    requirements.append((operation_ref, target.endpoint_ref,
                                         'average_phase_region_mismatch', target.phase, region))
                    continue
                previous = claims.setdefault(template_ref, operation_ref)
                if previous != operation_ref:
                    requirements.append((template_ref, 'average_template_claim_conflict'))
                    continue
                share = Fraction(*fraction)
                for index, quantity in enumerate(source.source_quantities):
                    if quantity.value is None:
                        requirements.append((operation_ref, target.endpoint_ref,
                                             'average_work_quantity_unresolved'))
                    else:
                        contributions[template_ref][index] += quantity.value * float(share) / denominator
            for index, quantity in enumerate(source.discarded_quantities):
                if quantity.value is None:
                    requirements.append((operation_ref, target.endpoint_ref,
                                         'average_discarded_quantity_unresolved'))
                else:
                    discarded[(operation_ref, index)] += quantity.value / denominator

        for index, expected in enumerate(mean.quantities):
            represented = sum(values.get(index, 0.) for template, values in contributions.items()
                              if claims.get(template) == operation_ref)
            represented += discarded[(operation_ref, index)]
            if expected.value is None or not isclose(represented, expected.value,
                                                     rel_tol=1e-9, abs_tol=1e-9):
                requirements.append((operation_ref, 'average_work_not_conserved', index,
                                     expected.value, represented))
            audit.append(('average_source_reconstruction', operation_ref, index,
                          expected.value, represented,
                          expected.value is not None and isclose(represented, expected.value,
                                                                 rel_tol=1e-9, abs_tol=1e-9)))

    requirements = tuple(dict.fromkeys(requirements))
    if requirements:
        audit.append(('average_replacement', 'blocked', requirements))
        return replace(projection, requirements=requirements, audit=tuple(audit))

    replaced_operations = []
    for operation in projection.operations:
        values = contributions.get(operation.instance_id)
        if values is None:
            replaced_operations.append(operation)
            continue
        divisor = periodic_count if regions[operation.instance_id] == 'body' else 1
        quantities = tuple(replace(quantity, value=values[index]/divisor)
                           for index, quantity in enumerate(operation.quantities))
        replaced_operations.append(replace(operation, quantities=quantities))
        audit.append(('average_template_replacement', operation.instance_id, divisor,
                      tuple(q.value for q in quantities)))
    by_operation = {row.instance_id: row for row in replaced_operations}
    replaced_allocations = tuple(replace(row, quantities=by_operation[row.operation_ref].quantities)
                                 for row in projection.allocations)
    replaced_sources = tuple(averaged_sources.get(row.endpoint_ref, row) for row in projection.sources)
    audit.append(('average_replacement', 'applied', len(claims)))
    return TemplateWorkProjection(tuple(replaced_operations), replaced_allocations,
        replaced_sources, (), tuple(audit))


def bind_template_work(templates, symbolic_work, event_work, event_records, periodic_count,
                       workload_binding=None):
    operations,event_map,regions = maps(templates)
    by_operation = {}
    for event_ref,operation_ref in event_map.items():
        by_operation.setdefault(operation_ref,[]).append(event_ref)
    result,allocations,requirements,audit = [],[],[],[]
    event_shares,sources,source_requirements,repair_audit = _source_allocations(
        templates,symbolic_work,event_work,event_records)
    requirements.extend(source_requirements)
    reconciled, repair_audit = _reconcile_symbolic_issues(symbolic_work, sources, repair_audit)
    requirements.extend(reconciled)
    audit.extend(repair_audit)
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
    projection = TemplateWorkProjection(tuple(result),tuple(allocations),sources,
        tuple(dict.fromkeys(requirements)),tuple(audit))
    projection = _apply_average_work(projection, workload_binding, regions, periodic_count)
    # Only the proven coordinate x participant allocation can authorize an
    # explicit work amount. A FLOPs/shape mismatch is never such a proof.
    from ..work_partitions import partition_marker
    certified = []
    allocations_by_operation = {row.operation_ref: row for row in projection.allocations}
    average_blocked = any(row[:2] == ('average_replacement', 'blocked') for row in projection.audit)
    for operation in projection.operations:
        owners = tuple(s for s in projection.sources
                       if operation.instance_id in dict(s.operation_shares))
        flops = next((q.value for q in operation.quantities if q.metric == 'flops'), None)
        allocation = allocations_by_operation.get(operation.instance_id)
        if (operation.family == 'gemm' and flops is not None and owners and
                allocation is not None and not allocation.issues and not average_blocked and
                all(not s.issues and
                    s.participant_partition_error is not None and s.participant_partition_error[0] == 0 and
                    _quantities_conserved(s.source_quantities, s.allocated_quantities, s.discarded_quantities)
                    for s in owners)):
            marker = partition_marker(operation, tuple(s.endpoint_ref for s in owners), flops)
            if marker is not None:
                operation = replace(operation, attributes=operation.attributes + (marker,))
        certified.append(operation)
    return replace(projection, operations=tuple(certified))
