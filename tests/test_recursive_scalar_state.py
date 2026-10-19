"""Control state is scoped, ordered and distinct from dependency closure."""

import pytest

pytest.importorskip('tilelang')
from tilelang import tvm
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, leaves, root_domain
from tilesight_for_tilelang.semantics.dependencies.domains import constant

t=tvm.tirx


def scalar(name='s',dtype='int32'):
    return t.decl_buffer((1,),dtype,name=name,scope='local.var')


def store(s,v):
    return t.BufferStore(s,t.IntImm(s.dtype,v) if type(v) is int else v,[0])


def read(s):return t.BufferLoad(s,[0])


def parse(*statements,context=None):
    return interpret(extract_structure(statements[0] if len(statements)==1 else t.SeqStmt(list(statements))),
                     lambda n,d:(n.source,),domain=root_domain(context))


def domains(result):return [n.domain for n in leaves(result)]


def loop(k,count,body,start=0,kind=None):
    return t.For(k,start,count,t.ForKind.SERIAL if kind is None else kind,body)


def test_initialization_updates_and_entry_snapshots_are_separate():
    s=scalar(); ctx=ExpressionContext({})
    result=parse(store(s,3),store(s,read(s)+2),t.Evaluate(read(s)),context=ctx)
    before,update,after=domains(result)
    assert s.data not in before.expression_context.scalar_buffers
    assert constant(read(s),update)==3
    assert constant(read(s),after)==5
    assert not ctx.loads and not ctx.scalar_buffers


def test_nested_sequence_and_scoped_binding_export_only_scalar_values():
    s=scalar(); v=t.Var('v','int32')
    scope=t.SBlock([],[],[],'scope',t.SeqStmt([t.Bind(v,t.IntImm('int32',7)),store(s,v),t.Evaluate(v)]))
    result=parse(store(s,0),t.SBlockRealize([],t.const(True,'bool'),scope),t.Evaluate(read(s)))
    last=domains(result)[-1]
    assert constant(read(s),last)==7
    assert v not in last.expression_context.vmap
    assert v not in last.expression_context.definitions


@pytest.mark.parametrize('same',[True,False])
def test_equal_only_branch_exit_has_no_forged_definition(same):
    s=scalar(); p=t.Var('p','bool')
    result=parse(store(s,0),t.IfThenElse(p,store(s,7),store(s,7 if same else 8)),t.Evaluate(read(s)))
    last=domains(result)[-1]
    assert constant(read(s),last)==(7 if same else None)
    assert last.expression_context.definitions.get(s.data) is None


@pytest.mark.parametrize('condition,expected',[(True,7),(False,0)])
def test_constant_branch_and_missing_else(condition,expected):
    s=scalar()
    result=parse(store(s,0),t.IfThenElse(t.const(condition,'bool'),store(s,7),None),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1])==expected


def test_unknown_missing_else_does_not_export_one_arm():
    s=scalar(); p=t.Var('p','bool')
    result=parse(store(s,0),t.IfThenElse(p,store(s,7),None),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


@pytest.mark.parametrize('count,expected',[(0,0),(1,1),(4,4)])
def test_counter_initial_value_is_not_a_multi_iteration_invariant(count,expected):
    s=scalar(); k=t.Var('k','int32')
    result=parse(store(s,0),loop(k,count,t.SeqStmt([t.Evaluate(read(s)),store(s,read(s)+1)])),t.Evaluate(read(s)))
    visits=domains(result)
    assert constant(read(s),visits[-1])==expected
    if count>1:assert constant(read(s),visits[1]) is None


def test_loop_bounds_use_entry_state_before_modified_scalar_invalidation():
    s=scalar(); k=t.Var('k','int32')
    result=parse(store(s,3),loop(k,read(s),store(s,7)),t.Evaluate(read(s)))
    body=domains(result)[1]
    assert body.axes[-1].extent==3
    assert constant(read(s),body) is None
    assert constant(read(s),domains(result)[-1])==7


def test_read_only_initialized_bounds_survive_nested_loops():
    eff=scalar('eff'); nu=scalar('nu'); k=t.Var('k','int32'); j=t.Var('j','int32')
    result=parse(store(eff,64),store(nu,64),loop(k,read(eff),
        loop(j,read(nu)-1,t.Evaluate(read(nu)),start=1)),t.Evaluate(read(eff)))
    body=domains(result)[2]
    assert [(a.start,a.extent) for a in body.axes]==[(0,64),(1,63)]
    assert constant(read(nu),body)==64
    assert constant(read(eff),domains(result)[-1])==64


@pytest.mark.parametrize('kind',[t.ForKind.SERIAL,t.ForKind.PARALLEL])
def test_axis_dependent_exit_never_leaks_free_coordinate(kind):
    s=scalar(); k=t.Var('k','int32')
    result=parse(store(s,0),loop(k,4,store(s,k),kind=kind),t.Evaluate(read(s)))
    last=domains(result)[-1]
    assert constant(read(s),last) is None
    assert k not in last.expression_context.ranges


def test_single_iteration_substitutes_actual_coordinate():
    s=scalar(); k=t.Var('k','int32')
    result=parse(store(s,0),loop(k,1,store(s,k),start=5),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1])==5


def test_block_allocations_are_identity_scoped_not_name_scoped():
    outer=scalar('s'); inner=scalar('s')
    block=t.SBlock([],[],[],'inner',t.SeqStmt([store(inner,8),store(outer,7)]),alloc_buffers=[inner])
    result=parse(store(outer,0),t.SBlockRealize([],t.const(True,'bool'),block),t.Evaluate(read(outer)))
    last=domains(result)[-1]
    assert constant(read(outer),last)==7
    assert inner.data not in last.expression_context.scalar_buffers


def test_unsupported_wrapper_invalidates_prior_scalar_facts():
    s=scalar()
    result=parse(store(s,0),t.AttrStmt(t.IntImm('int32',0),'unknown_effect',1,store(s,8)),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


def test_address_escape_invalidated_before_generic_loop_first_use():
    s=scalar(); k=t.Var('k','int32')
    call=t.Evaluate(t.call_extern('int32','opaque',t.call_intrin('handle','tirx.address_of',read(s))))
    result=parse(store(s,0),loop(k,4,t.SeqStmt([t.Evaluate(read(s)),call])),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[1]) is None
    assert constant(read(s),domains(result)[-1]) is None


def test_thread_roles_do_not_export_one_roles_private_value():
    s=scalar(); tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,128),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    body=t.SeqStmt([store(s,0),t.IfThenElse(tx<64,store(s,1),store(s,2)),t.Evaluate(read(s))])
    result=parse(t.AttrStmt(iv,'thread_extent',128,body))
    assert constant(read(s),domains(result)[-1]) is None


def test_unsafe_scalar_update_does_not_preserve_stale_value():
    s=scalar(dtype='int8')
    result=parse(store(s,127),store(s,t.Add(read(s),t.IntImm('int8',1))),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


def test_nonzero_scalar_index_is_not_treated_as_scalar_value():
    s=scalar()
    result=parse(store(s,0),t.BufferStore(s,t.IntImm('int32',7),[1]),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


@pytest.mark.parametrize('predicate,expected',[(False,0),(True,7),(None,None)])
def test_predicated_scalar_stores(predicate,expected):
    s=scalar(); pred=t.Var('p','bool') if predicate is None else t.const(predicate,'bool')
    result=parse(store(s,0),t.BufferStore(s,t.IntImm('int32',7),[0],predicate=pred),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1])==expected


def test_bound_pointer_alias_is_invalidated_before_generic_loop_body():
    s=scalar(); k=t.Var('k','int32'); ptr=t.Var('ptr','handle')
    ctx=ExpressionContext({});ctx.assign_scalar(s,t.IntImm('int32',0))
    ctx.vmap[ptr]=s.data
    body=t.SeqStmt([t.Evaluate(read(s)),t.Evaluate(t.call_extern('int32','opaque',ptr))])
    result=parse(loop(k,4,body),t.Evaluate(read(s)),context=ctx)
    assert constant(read(s),domains(result)[0]) is None
    assert constant(read(s),domains(result)[-1]) is None
    assert int(ctx.loads[s.data])==0


@pytest.mark.parametrize('direct',[False,True])
def test_uninterpreted_pointer_binding_does_not_hide_address_escape(direct):
    s=scalar(); ptr=t.Var('ptr','handle')
    address=s.data if direct else t.call_intrin('handle','tirx.address_of',read(s))
    result=parse(store(s,0),t.Bind(ptr,address),store(s,7),
                 t.Evaluate(t.call_extern('int32','opaque',ptr)),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


def test_call_in_data_store_rhs_invalidates_escaped_control_scalar():
    s=scalar(); output=t.decl_buffer((1,),'int32',name='output')
    call=t.call_extern('int32','opaque',t.call_intrin('handle','tirx.address_of',read(s)))
    result=parse(store(s,0),t.BufferStore(output,call,[0]),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1]) is None


def test_disabled_store_does_not_execute_rhs_call():
    s=scalar(); output=t.decl_buffer((1,),'int32',name='output')
    call=t.call_extern('int32','opaque',t.call_intrin('handle','tirx.address_of',read(s)))
    result=parse(store(s,0),t.BufferStore(output,call,[0],predicate=t.const(False,'bool')),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[-1])==0


def test_uninterpreted_scope_effect_is_invalidated_before_generic_body():
    s=scalar(); k=t.Var('k','int32')
    unknown=t.AttrStmt(t.IntImm('int32',0),'unknown_effect',1,t.Evaluate(42))
    result=parse(store(s,5),loop(k,4,t.SeqStmt([t.Evaluate(read(s)),unknown])),t.Evaluate(read(s)))
    assert constant(read(s),domains(result)[1]) is None
    assert constant(read(s),domains(result)[-1]) is None


def test_scope_inventory_does_not_use_mutable_entry_value_to_prune_effect():
    s=scalar('s'); x=scalar('x'); k=t.Var('k','int32')
    block=t.SBlock([],[],[],'dynamic',t.Evaluate(42))
    conditional=t.SBlockRealize([],read(s)==0,block)
    result=parse(store(s,0),store(x,5),loop(k,4,t.SeqStmt([
        t.Evaluate(read(x)),store(s,read(s)+1),conditional])),t.Evaluate(read(x)))
    assert constant(read(x),domains(result)[2]) is None
    assert constant(read(x),domains(result)[-1]) is None


def test_branch_condition_call_escape_reaches_both_arms_and_continuation():
    s=scalar()
    pred=t.call_extern('bool','opaque_predicate',t.call_intrin('handle','tirx.address_of',read(s)))
    result=parse(store(s,5),t.IfThenElse(pred,t.Evaluate(read(s)),t.Evaluate(read(s))),t.Evaluate(read(s)))
    assert all(constant(read(s),d) is None for d in domains(result)[1:])


def test_branch_condition_does_not_eagerly_execute_unselected_arm_calls():
    s=scalar()
    call=t.Evaluate(t.call_extern('int32','opaque',t.call_intrin('handle','tirx.address_of',read(s))))
    result=parse(store(s,5),t.IfThenElse(t.const(False,'bool'),call,t.Evaluate(read(s))),t.Evaluate(read(s)))
    assert all(constant(read(s),d)==5 for d in domains(result)[1:])


def test_unknown_pure_branch_predicate_preserves_read_only_state():
    s=scalar(); p=t.Var('p','bool')
    result=parse(store(s,5),t.IfThenElse(p,t.Evaluate(read(s)),t.Evaluate(read(s))),t.Evaluate(read(s)))
    assert all(constant(read(s),d)==5 for d in domains(result)[1:])


def walk(node):
    yield node
    for _,child in node.children:yield from walk(child)


@pytest.mark.parametrize('name',['gemm','gqa','gelu','sum'])
def test_frozen_examples_capture_scalar_context_without_production_cutover(name):
    from conftest import example_request
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    request=example_request(name);source=resolve(request)
    captured=capture(source.prim_func,target_arch=request.target_arch,pass_configs=dict(source.pass_configs))
    variables=list(captured.planned.params)
    for buffer in captured.planned.buffer_map.values():
        for dim in buffer.shape:
            t.stmt_functor.post_order_visit(dim,lambda n:variables.append(n) if isinstance(n,t.Var) else None)
    bindings={v:int(request.bindings[v.name]) for v in variables if v.name in request.bindings}
    result=interpret(extract_structure(captured.planned.body),lambda n,d:(n.source,),
                     domain=root_domain(ExpressionContext(bindings)))
    active=[n for n in walk(result) if not n.domain.empty]
    loop_gaps=[g for n in active for g in n.gaps if g.startswith('loop_domain_')]
    assert not loop_gaps
    if name=='gqa':
        counts={(a.start,a.extent) for n in active for a in n.domain.axes if a.execution=='temporal'}
        assert {(0,64),(1,63)}<=counts
    if name=='gemm':
        bodies=[n.domain for n in active if any(a.execution=='temporal' and a.extent==128 for a in n.domain.axes)]
        assert bodies
        # Each role modifies its own counter; the other role's untouched counter
        # may still be zero and must not be confused with that recurrence.
        assert all(any(constant(read(b),d) is None for b in d.expression_context.scalar_buffers.values()
                       if b.name in ('gi_prod','gi_cons')) for d in bodies)
