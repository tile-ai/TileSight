from dataclasses import replace
from types import SimpleNamespace as NS

from tilesight_for_tilelang.semantics.model_facts import Quantity
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.contracts import EventDomain
from tilesight_for_tilelang.semantics.scheduling_plan.ws_dependency.series import Series
from tilesight_for_tilelang.semantics.ws_projection.work import bind_symbolic_work, union_terms, measure


def fixture(count=10, domains=None, weights=((1, 4), (3, 4)), total=100.):
    names = tuple('event'+str(i) for i in range(len(weights)))
    events = tuple(NS(event_id=n, endpoint_ref='work', source=NS(work_ownership='local', source_work_ref='src'),
        partition_kind='per_thread' if w else 'collective', participation_fraction=w) for n, w in zip(names, weights))
    records = tuple(EventDomain(n, 'k', tuple(s), 'resolved') for n, s in zip(names,
        domains if domains is not None else [(Series(0, 1, count),)]*len(weights)))
    p = NS(scope_id='ws', events=events, event_domains=records, flips=(NS(event_id='flip'),))
    row = NS(instance_id='work', source_id='src', loop_ref='k', invocation_count=count,
        total_quantities=(Quantity('flops','flops',total,'declared'),), issues=(), assumptions=(),
        variable_quantities=False, multiplicity=(16,1))
    ledger = NS(scope_id='ws', rows=(row,), external_references=(), status='complete')
    return p, ledger


def test_symbolic_work_conserves_threads_and_does_not_multiply_cost_weight_again():
    p, ledger = fixture()
    work = bind_symbolic_work(p, ledger)
    assert work.status == 'complete'
    assert [e.invocation_quantities[0].value for e in work.events] == [2.5, 7.5]
    assert [e.total_quantities[0].value for e in work.events] == [25, 75]
    assert work.rows[0].allocated_totals == ledger.rows[0].total_quantities
    assert work.rows[0].partition_error == (0,1)
    assert work.zero_work_flips == ('flip',)


def test_union_and_partition_support_disjoint_residues_and_overlapping_fragments():
    assert measure(union_terms((Series(0,1,5), Series(3,1,5)))) == 8
    p, ledger = fixture(domains=[(Series(0,2,5),), (Series(1,2,5),)], weights=(None,None))
    work = bind_symbolic_work(p, ledger)
    assert work.status == 'complete' and work.rows[0].support_count == 10
    assert [e.total_quantities[0].value for e in work.events] == [50,50]


def test_equal_total_weights_do_not_hide_overlapping_and_underweighted_rounds():
    p, ledger = fixture(domains=[(Series(0,1,5),), (Series(0,1,10),)], weights=((1,1),(1,2)))
    work = bind_symbolic_work(p, ledger)
    assert work.status == 'partial'
    assert 'work_partition_not_conservative_per_coordinate' in work.rows[0].issues
    assert all(e.invocation_quantities[0].value is None for e in work.events)


def test_all_members_missing_same_rounds_is_detected_against_ledger():
    p, ledger = fixture(domains=[(Series(0,1,5),)]*2)
    work = bind_symbolic_work(p, ledger)
    assert work.rows[0].partition_error == (0,1)
    assert 'work_invocation_count_mismatch' in work.rows[0].issues
    assert work.status == 'partial'


def test_unknown_invocation_count_keeps_origin_issue_without_false_mismatch():
    p, ledger = fixture()
    ledger.rows[0].invocation_count = None
    ledger.rows[0].issues = ('logical_element_predicate_unresolved',)
    work = bind_symbolic_work(p, ledger)
    assert work.status == 'partial'
    assert 'logical_element_predicate_unresolved' in work.rows[0].issues
    assert 'work_invocation_count_mismatch' not in work.rows[0].issues


def test_unknown_domain_quantity_and_axis_never_become_zero_or_partial_allocation():
    p, ledger = fixture()
    p.event_domains = (replace(p.event_domains[0], status='unresolved', issues=('source-predicate-pending',)), p.event_domains[1])
    work = bind_symbolic_work(p, ledger)
    assert work.status == 'partial' and work.rows[0].support_count is None
    assert all(e.total_quantities[0].value is None for e in work.events)
    assert 'source-predicate-pending' in work.rows[0].issues
    p, ledger = fixture(total=None)
    assert 'work_quantity_unresolved' in bind_symbolic_work(p, ledger).rows[0].issues
    p, ledger = fixture()
    p.event_domains = (replace(p.event_domains[0], loop_ref='other'), p.event_domains[1])
    assert 'work_axis_mismatch' in bind_symbolic_work(p, ledger).rows[0].issues


def test_collective_double_charge_is_rejected_but_zero_work_events_survive():
    p, ledger = fixture(weights=(None,None))
    assert bind_symbolic_work(p, ledger).status == 'partial'
    ledger.rows[0].total_quantities = ()
    work = bind_symbolic_work(p, ledger)
    assert work.status == 'complete' and len(work.events) == 2
    assert all(not e.total_quantities for e in work.events)
    p, ledger = fixture(weights=(None,None), total=0.)
    work = bind_symbolic_work(p, ledger)
    assert work.status == 'complete'
    assert all(e.total_quantities[0].value == 0. for e in work.events)


def test_once_and_trillion_iteration_records_are_constant_size():
    p, ledger = fixture(count=1)
    p.event_domains = tuple(replace(d, loop_ref=None) for d in p.event_domains)
    ledger.rows[0].loop_ref = None
    once = bind_symbolic_work(p, ledger)
    assert once.status == 'complete' and once.rows[0].support_count == 1
    p, ledger = fixture(count=10**12)
    large = bind_symbolic_work(p, ledger)
    assert large.status == 'complete' and len(large.events) == len(once.events) == 2
    assert large.rows[0].allocated_totals[0].value == 100


def test_conservative_support_and_fragment_budget_remain_reported():
    p, ledger = fixture(domains=[(Series(0,1,5),)]*2)
    p.event_domains = tuple(replace(d, assumptions=('possible_read',)) for d in p.event_domains)
    work = bind_symbolic_work(p, ledger)
    assert work.status == 'partial'
    assert 'event_domain_is_allocation_support; not_actual_execution_count' in work.rows[0].assumptions
    p, ledger = fixture(count=8, domains=[(Series(0,1,5), Series(3,1,5))]*2)
    work = bind_symbolic_work(p, ledger, fragment_limit=1)
    assert 'work_domain_fragment_budget' in work.rows[0].issues
