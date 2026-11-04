from dataclasses import replace
from types import SimpleNamespace as NS
from tilesight_for_tilelang.semantics.model_facts import Quantity
from tilesight_for_tilelang.semantics.ws_projection.finite_reference import allocate_quantities


def test_partitioned_scalar_conserves_work_across_rounds():
    row = NS(total_quantities=(Quantity('operation_count', 'operations', 256., 'scalar_invocation'),))
    events = {n: NS(partition_kind='per_thread', participation_fraction=f)
              for n, f in (('a', (1, 4)), ('b', (3, 4)))}
    instances = [NS(instance_id=n+str(k), event_ref=n, coordinate=k) for k in range(2) for n in events]
    values, issues = allocate_quantities(row, instances, events)
    assert not issues
    assert values['a0'][0].value == 32
    assert values['b1'][0].value == 96
    assert sum(q[0].value for q in values.values()) == 256


def test_collective_uses_full_work_once_and_never_guesses_split():
    row = NS(total_quantities=(Quantity('declared_read_bytes', 'bytes', 2048., 'collective_invocation'),))
    events = {n: NS(partition_kind='warpgroup_compute', participation_fraction=None) for n in ('a','b')}
    instance = NS(instance_id='a0', event_ref='a', coordinate=0)
    values, issues = allocate_quantities(row, [instance], events)
    assert not issues and values['a0'][0].value == 2048
    _, issues = allocate_quantities(row, [instance, NS(instance_id='b0', event_ref='b', coordinate=0)], events)
    assert issues == ('collective_work_partition_unresolved',)


def test_zero_cost_protocol_and_missing_work_are_distinct():
    events = {'a': NS(partition_kind='barrier', participation_fraction=None)}
    instance = NS(instance_id='a0', event_ref='a', coordinate=0)
    assert allocate_quantities(NS(total_quantities=()), [instance], events) == ({'a0': ()}, ())
    q = Quantity('flops', 'flops', 8., 'collective_invocation')
    assert allocate_quantities(NS(total_quantities=(q,)), [], events)[1] == ('positive_work_without_event',)
    assert allocate_quantities(NS(total_quantities=(replace(q,value=None),)), [instance], events)[1]
    assert allocate_quantities(NS(total_quantities=(replace(q,value=None),)), [], events)[1] == ('unknown_work_without_event',)


def test_single_remaining_thread_cell_is_not_normalized_to_full_work():
    q = Quantity('operation_count', 'operations', 128., 'scalar_invocation')
    events = {'a':NS(partition_kind='per_thread',participation_fraction=(1,2))}
    _, issues = allocate_quantities(NS(total_quantities=(q,)),
        [NS(instance_id='a0',event_ref='a',coordinate=0)], events)
    assert issues == ('thread_work_partition_not_conservative',)


def test_completion_targets_do_not_delay_issue_and_preserve_later_consumers():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.events import project_completion_events
    from tilesight_for_tilelang.semantics.model_facts import Operation
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Dependency as D
    ops = tuple(Operation(n,n,'a','synchronization','wait','int32') for n in ('a','b','c','f'))
    edges = (D('a','done','b','done',0),D('b','start','c','start',0),D('b','done','f','done',0))
    rows, projected, markers = project_completion_events(ops,edges,('f',))
    assert markers == (('b','b:completion'),)
    assert D('a','done','b:completion','start',0) in projected
    assert D('b','done','b:completion','start',0) in projected
    assert D('b:completion','done','f','start',0) in projected
    assert D('b','start','c','start',0) in projected
    assert all(e.target_event=='start' for e in projected)


def test_cast_store_uses_target_bytes_and_preserves_both_event_kinds():
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.conversions import converting_stores
    from tilesight_for_tilelang.semantics.model_facts import Operation, Access
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.contracts import Dependency as D
    src = Access('in','register','read','float32',(8,),(0,),(8,),element_bytes=4)
    dst = Access('out','smem','write','float16',(8,),(0,),(8,),element_bytes=2)
    op = Operation('copy','s','a','copy','copy','float32',
        (Quantity('declared_read_bytes','bytes',32.,'collective'),Quantity('declared_write_bytes','bytes',16.,'collective')),
        (src,dst))
    rows, edges, _ = converting_stores((op,), (D('x','done','copy','start',0),D('copy','done','y','start',0)))
    assert rows[0].quantities[0].value == 8
    assert rows[1].quantities[0].value == 16
    assert rows[1].accesses[0].buffer != src.buffer
    assert D('x','done','copy:cast','start',0) in edges
    assert D('copy:cast','done','copy','start',0) in edges
    assert D('copy','done','y','start',0) in edges


def test_reused_values_bind_same_round_and_thread_cell():
    from tilesight_for_tilelang.semantics.ws_projection.value_reuse import reuse_dependencies
    def instance(name, source, k):
        return NS(instance_id=name,event_ref=name,source_work_ref=source,endpoint_ref=source+':occ',
                  axis_ref='k',coordinate=k,kind='thread_event',work_ownership='local')
    instances = (instance('a0','a',0),instance('a1','a',1),instance('b1','b',1))
    participant = NS(frame=('x',),box=NS(bounds=((0,32),)))
    events = {i.event_ref:NS(participants=participant) for i in instances}
    sources = {'a':NS(fact=NS(attributes=())), 'b':NS(fact=NS(attributes=(('reuse_source','a'),)))}
    edges, issues = reuse_dependencies(NS(scope_id='ws',instances=instances),events,sources)
    assert not issues and len(edges)==1
    assert (edges[0].source,edges[0].target)==('ws:a1','ws:b1')
    events['b1'] = NS(participants=NS(frame=('x',),box=NS(bounds=((32,64),))))
    assert reuse_dependencies(NS(scope_id='ws',instances=instances),events,sources)[1]
