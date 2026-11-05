from dataclasses import replace
from types import SimpleNamespace
import pytest
from conftest import needs_tilelang
from test_tile_work_binding import draft, scalar
from test_latency_coverage_costs import access
from tilesight_for_tilelang.semantics.model_facts import Operation, Quantity, Access, Dependency
from tilesight_for_tilelang.semantics.scheduling_plan.composition.operation_graph import normalize_operation_graph
from tilesight_for_tilelang.semantics.scheduling_plan.composition.tile_work_binding import bind_tile_work


def test_converting_shared_copy_preserves_both_bytes_and_completion():
    op = Operation('copy','src','actor','copy','copy','float32',
        (Quantity('declared_read_bytes','bytes',65536.,'collective_invocation'),
         Quantity('declared_write_bytes','bytes',32768.,'collective_invocation')),
        (access('a','global','read'),access('b','smem','write','bfloat16',2)))
    table=draft(op,scalar('after'))
    edge=Dependency('copy','done','after','start',2)
    table=replace(table,pipelines=(replace(table.pipelines[0],dependencies=(edge,)),))
    normalized,_=normalize_operation_graph(table)
    bound=bind_tile_work(normalized)
    assert not bound.requirements
    load,cast,store=bound.operations[:3]
    assert load.primitive.bytes==65536 and store.primitive.bytes==32768
    assert cast.primitive.count==16384
    assert store.primitive.dst_storage=='smem'
    assert edge in normalized.pipelines[0].dependencies
    assert normalize_operation_graph(normalized)[0]==normalized


def test_shared_fill_consumes_closed_bytes_once():
    op=Operation('fill','src','actor','fill','fill','bfloat16',
        (Quantity('declared_write_bytes','bytes',8192.,'collective_invocation'),
         Quantity('declared_write_elements','elements',4096.,'collective_invocation')),
        (access('s','smem','write','bfloat16',2),),multiplicity=(4,1))
    result=bind_tile_work(draft(op))
    assert not result.requirements
    assert result.operations[0].primitive.bytes==8192
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.tile_work_binding import close_program
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.validation import validate_analyzable_table
    validate_analyzable_table(close_program(draft(op), result))
    assert result.assumptions==(('fill','shared_fill_constant_generation_cost_omitted'),)


def test_only_certified_gemm_mismatch_uses_explicit_work():
    from tilesight_for_tilelang.semantics.work_partitions import partition_marker
    op=Operation('gemm','source','actor','gemm','gemm','float16',
        (Quantity('flops','flops',1048576.,'collective_invocation'),),
        (access('a','smem','read','float16',2),access('b','smem','read','float16',2),
         access('c','register','write')),
        attributes=(('m','128'),('n','64'),('k','128')))
    assert bind_tile_work(draft(op)).requirements
    certified=replace(op,attributes=op.attributes+(partition_marker(op,('endpoint',),1048576.),))
    result=bind_tile_work(draft(certified))
    assert not result.requirements
    assert result.operations[0].primitive.assigned_flops==1048576.
    assert result.operations[0].primitive.m==128
    stale=replace(certified,quantities=(replace(op.quantities[0],value=524288.),))
    assert bind_tile_work(draft(stale)).requirements
    normal=replace(op,quantities=(replace(op.quantities[0],value=2097152.),))
    assert bind_tile_work(draft(normal)).operations[0].primitive.assigned_flops is None


@needs_tilelang
def test_right_shift_safety_does_not_accept_invalid_shift():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.expressions import _safe_value
    t=tvm.tirx;ctx=ExpressionContext({})
    for shift,expected in [(0,True),(7,True),(31,True),(32,False),(-1,False)]:
        value=t.call_intrin('int32','tirx.shift_right',t.IntImm('int32',8192),t.IntImm('int32',shift))
        assert _safe_value(value,ctx)==expected


@needs_tilelang
def test_partial_data_predicate_specializes_only_loop_attribution():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    t=tvm.tirx;k=t.Var('k','int32');s=t.decl_buffer((1,),'int32',scope='shared')
    selected=select_branches(analyze_structure(t.For(k,0,4,t.ForKind.SERIAL,
        t.IfThenElse(k<t.BufferLoad(s,[0]),t.Evaluate(1),t.Evaluate(2)))))
    choice,=selected.selections
    assert choice.arm=='then' and choice.basis=='assumed_first'
    assert choice.representative_bindings[0][-1]==0
    assert any(r.status in ('runtime', 'unresolved') for r in selected.queries.results)


@needs_tilelang
def test_zero_trip_loop_has_no_claimed_instances():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t=tvm.tirx;k=t.Var('k','int32');a=t.decl_buffer((4,),'int32')
    program=t.SeqStmt([t.BufferStore(a,1,[0]),t.For(k,0,0,t.ForKind.SERIAL,t.BufferStore(a,2,[k]),
        annotations={'tl_pipelined_num_stages':t.IntImm('int32',2)}),t.BufferStore(a,3,[1])])
    result=normalize_execution_structure(select_branches(analyze_structure(program)))
    def walk(n):
        yield n
        for _,c in n.children:yield from walk(c)
    assert any(n.reason=='proven_zero_trip_loop' for n in walk(result.root))
    assert not any(n.kind=='pipeline_loop' for n in walk(result.root))
    inactive={o.operation_id for o in result.operations if o.disposition=='inactive'}
    assert not any(i.source_operation_id in inactive for i in result.instances)
    assert len(result.instances) == 2


@needs_tilelang
def test_equality_estimate_is_work_only_and_rejects_extra_unknown_mask():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import ScopedExpr, SourceRef
    from tilesight_for_tilelang.semantics.participant_counts import equality_count
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.participant_domains import ParticipantDomain
    from tilesight_for_tilelang.semantics.dependency_pass.geometry import Box
    from tilesight_for_tilelang.semantics.scheduling_plan.composition.program_table.finalize import _participant_fact
    t=tvm.tirx;tx=t.Var('tx','int32');unknown=t.Var('result','int32');ctx=ExpressionContext({})
    ctx.bind_range(tx,tvm.ir.Range.from_min_extent(0,512))
    eq=t.EQ(tx%32,unknown)
    p=ScopedExpr(eq,None,SourceRef(('x',)),partial_value=eq)
    axes=(SimpleNamespace(variable=tx),)
    count,assumptions=equality_count((p,),axes,((0,512),),ctx)
    assert count==16 and assumptions
    for out_of_domain in (-1, 40):
        impossible = replace(p, partial_value=t.EQ(tx % 32, out_of_domain))
        assert equality_count((impossible,), axes, ((0,512),), ctx)[0] is None
    domain=ParticipantDomain(('threadIdx.x',),Box(((0,512),)),False,False,
        membership_definite=False,workload_count_estimate=count,workload_count_assumptions=assumptions)
    assert not domain.exact_membership
    assert _participant_fact(domain,None).status=='assumed_equality'
    other=replace(p,partial_value=unknown>0)
    assert equality_count((p,other),axes,((0,512),),ctx)[0] is None
    false=replace(p,value=t.const(False,'bool'),partial_value=None)
    assert equality_count((p,false),axes,((0,512),),ctx)[0] is None


@needs_tilelang
def test_supplied_input_lookup_uses_branch_bounds_without_sibling_leak():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    t=tvm.tirx;i=t.Var('i','int32');b=t.decl_buffer((128,),'int32',name='ids')
    ctx=ExpressionContext({});ctx.contents[b.data]=((128,),tuple(range(128)));ctx.content_views[b.data]=b
    value=t.BufferLoad(b,[i]);condition=value!=t.max(0,t.min(value,255))
    inner=t.IfThenElse(condition,t.Evaluate(1),t.Evaluate(2))
    selected=select_branches(analyze_structure(t.For(i,0,256,t.ForKind.PARALLEL,
        t.IfThenElse(i<128,inner,inner)),ctx))
    choices=[c for c in selected.selections if 'ids' in c.condition]
    assert any(c.arm=='else' and c.basis=='resolved' for c in choices)
    assert any(c.basis=='incomplete_attribution' for c in choices)
