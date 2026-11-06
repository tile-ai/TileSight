"""Bind ledger quantities to symbolic P2 event domains, never to unrolled nodes."""
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction
from math import fsum, isclose

from .relations import intersection
from ..scheduling_plan.ws_dependency.series import Series


class DomainBudgetExceeded(Exception):
    pass


def union_terms(series, *, limit=16384):
    """Exact union indicator as signed intersections; cost depends on fragments."""
    terms = {}
    for value in dict.fromkeys(series):
        if not value.count:
            continue
        if value.step == 0 or value.count == 1:
            value = Series(value.first, 0, 1)
        delta = defaultdict(int, {value: 1})
        for other, coefficient in terms.items():
            common = intersection(value, other)
            if common is not None:
                if common.count == 1:
                    common = Series(common.first, 0, 1)
                delta[common] -= coefficient
        for key, coefficient in delta.items():
            terms[key] = terms.get(key, 0) + coefficient
            if not terms[key]:
                del terms[key]
        if len(terms) > limit:
            raise DomainBudgetExceeded('work_domain_fragment_budget')
    return tuple(terms.items())


def measure(terms):
    return sum(s.count * coefficient for s, coefficient in terms)


def intersection_measure(left, right):
    return sum(a*b*common.count for x, a in left for y, b in right
               if (common := intersection(x, y)) is not None)


@dataclass(frozen=True)
class EventWork:
    event_ref: str
    endpoint_ref: str
    source_work_ref: str
    loop_ref: str | None
    coordinates: tuple
    domain_status: str
    ownership: str
    occurrence_count: int | None
    weight: tuple | None
    invocation_quantities: tuple
    total_quantities: tuple
    multiplicity: tuple | None
    assumptions: tuple = ()
    issues: tuple = ()


@dataclass(frozen=True)
class RowAllocation:
    endpoint_ref: str
    event_refs: tuple
    ledger_count: int | None
    support_count: int | None
    partition_error: tuple | None
    source_totals: tuple
    allocated_totals: tuple
    assumptions: tuple = ()
    issues: tuple = ()


@dataclass(frozen=True)
class SymbolicWork:
    scope_id: str
    events: tuple
    rows: tuple
    zero_work_flips: tuple
    external_references: tuple
    upstream_status: str
    issues: tuple = ()
    upstream_issues: tuple = ()

    @property
    def status(self):
        return 'partial' if (self.issues or self.upstream_status != 'complete' or
            any(e.issues for e in self.events) or any(r.issues for r in self.rows)) else 'complete'


def bind_symbolic_work(plan, ledger, *, fragment_limit=16384):
    if fragment_limit < 1:
        raise ValueError('fragment limit must be positive')
    if ledger.scope_id != plan.scope_id:
        raise ValueError('work ledger and P2 scope differ')
    domains = {d.event_id:d for d in plan.event_domains}
    rows = {r.instance_id:r for r in ledger.rows}
    if len(rows) != len(ledger.rows) or len(domains) != len(plan.event_domains):
        raise ValueError('duplicate work row or event domain')
    event_ids = {e.event_id for e in plan.events}
    if len(event_ids) != len(plan.events) or domains.keys() - event_ids:
        raise ValueError('duplicate event or foreign domain')
    grouped = defaultdict(list)
    for e in plan.events:
        grouped[e.endpoint_ref].append(e)
    event_work, audits, findings = [], [], []

    for endpoint in dict.fromkeys((*rows, *grouped)):
        members, row = grouped[endpoint], rows.get(endpoint)
        owned = [e for e in members if e.source.work_ownership == 'local']
        external = [e for e in members if e.source.work_ownership != 'local']
        for e in external:
            d = domains.get(e.event_id)
            event_work.append(EventWork(e.event_id, endpoint, e.source.source_work_ref,
                d.loop_ref if d else None, d.coordinates if d else (), d.status if d else 'unresolved',
                e.source.work_ownership, None, None, (), (), None,
                d.assumptions if d else (),
                (d.issues + (('event_occurrence_domain_unresolved',) if d.status == 'unresolved' else ()))
                if d else ('event_domain_missing',)))
        if not owned and row is None:
            continue
        issues = list(row.issues if row else ('ws_workload_row_missing',))
        if owned and external:
            issues.append('mixed_work_ownership')
        if row and any(e.source.source_work_ref != row.source_id for e in owned):
            issues.append('work_source_identity_mismatch')
        support, event_terms, counts, weights = None, {}, {}, {}
        for e in owned:
            d = domains.get(e.event_id)
            if d is not None:
                issues.extend(d.issues)
            if d is None or d.status == 'unresolved':
                issues.append('event_occurrence_domain_unresolved')
                continue
            if d.status not in ('resolved', 'empty', 'inactive') or d.status != 'resolved' and d.coordinates:
                raise ValueError('invalid P2 event domain')
            if row and d.loop_ref != row.loop_ref:
                issues.append('work_axis_mismatch')
        if not any(x in issues for x in ('event_occurrence_domain_unresolved', 'work_axis_mismatch')):
            try:
                for e in owned:
                    terms = union_terms(domains[e.event_id].coordinates, limit=fragment_limit)
                    event_terms[e.event_id] = terms
                    counts[e.event_id] = measure(terms)
                support = measure(union_terms((s for e in owned for s in domains[e.event_id].coordinates),
                                              limit=fragment_limit))
            except DomainBudgetExceeded as error:
                issues.append(str(error))
                support = None
        quantities = row.total_quantities if row else ()
        weighted_error = None
        if row and quantities and support is not None and row.invocation_count is not None and row.invocation_count != support:
            issues.append('work_invocation_count_mismatch')
        if row and quantities and any(q.value != 0 for q in quantities):
            if any(q.value is None for q in quantities):
                issues.append('work_quantity_unresolved')
            if support == 0 and any(q.value for q in quantities):
                issues.append('positive_work_without_event')
            for e in owned:
                if e.partition_kind == 'per_thread':
                    fraction = e.participation_fraction
                    if fraction is None or len(fraction) != 2 or fraction[1] <= 0:
                        issues.append('thread_work_weight_missing')
                        continue
                    weight = Fraction(*fraction)
                    if not 0 < weight <= 1:
                        issues.append('thread_work_weight_invalid')
                        continue
                else:
                    weight = Fraction(1)
                weights[e.event_id] = weight
            if support is not None and len(weights) == len(owned):
                first = sum(weights[e.event_id]*counts[e.event_id] for e in owned)
                second = sum(weights[a.event_id]*weights[b.event_id]*intersection_measure(
                    event_terms[a.event_id], event_terms[b.event_id]) for a in owned for b in owned)
                weighted_error = second - 2*first + support
                if weighted_error:
                    issues.append('work_partition_not_conservative_per_coordinate')
        else:
            weights = {e.event_id:Fraction(0) for e in owned}
        assumptions = list(row.assumptions if row else ())
        if row and row.variable_quantities:
            assumptions.append('per_operation_round_average')
        if any(domains[e.event_id].assumptions for e in owned if e.event_id in domains):
            assumptions.append('event_domain_is_allocation_support; not_actual_execution_count')
        amounts = []
        for e in owned:
            d = domains.get(e.event_id)
            count, weight = counts.get(e.event_id), weights.get(e.event_id)
            bound = not issues and support is not None and count is not None and weight is not None
            invocation = tuple(replace(q, value=(q.value/support*float(weight) if support else 0.)
                if bound else None) for q in quantities)
            total = tuple(replace(q, value=q.value*count if bound else None) for q in invocation)
            amounts.append(total)
            event_work.append(EventWork(e.event_id, endpoint, e.source.source_work_ref,
                d.loop_ref if d else None, d.coordinates if d else (), d.status if d else 'unresolved',
                e.source.work_ownership, count,
                (weight.numerator, weight.denominator) if weight is not None else None,
                invocation, total, row.multiplicity if row else None,
                tuple(assumptions) + (d.assumptions if d else ()), tuple(dict.fromkeys(issues))))
        totals = tuple(replace(q, value=(fsum(a[i].value for a in amounts) if not issues else None))
                       for i, q in enumerate(quantities))
        if not issues and any(not isclose(a.value, b.value, rel_tol=1e-10, abs_tol=1e-10)
                              for a, b in zip(quantities, totals)):
            issues.append('allocated_work_not_conserved')
        audits.append(RowAllocation(endpoint, tuple(e.event_id for e in owned),
            row.invocation_count if row else None, support,
            (weighted_error.numerator, weighted_error.denominator) if weighted_error is not None else None,
            quantities, totals, tuple(assumptions), tuple(dict.fromkeys(issues))))
    upstream = tuple(('ledger', issue) for issue in getattr(ledger, 'issues', ())) + tuple(
        ('source', source.source_id, source.phase, issue)
        for source in getattr(ledger, 'sources', ()) for issue in source.issues)
    return SymbolicWork(plan.scope_id, tuple(event_work), tuple(audits),
        tuple(f.event_id for f in plan.flips), ledger.external_references, ledger.status,
        tuple(findings), upstream)
