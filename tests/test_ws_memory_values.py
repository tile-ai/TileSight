"""Demanded WS memory values; no prefix-pattern matching or kernel execution."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


def native():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    return tvm, tvm.tirx, ExpressionContext


def ask(stmt, *, ws=True, context=None, which=-1, assumptions=()):
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.expression_index import build_query_index
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
    _, _, Context = native()
    tree=extract_structure(stmt); index=build_query_index(tree)
    use=[u for u in index.uses if u.operand=='condition'][which]
    return ExpressionResolver(index).resolve(ExpressionQuery(use.use_id,ws_scope=tree.source if ws else None),
        context or Context({}),assumptions=assumptions)


def check(t, value):
    return t.IfThenElse(value,t.Evaluate(1),None)


def test_shared_direct_write_preserves_ordinary_query_behavior():
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='shared')
    stmt=t.SeqStmt([t.BufferStore(s,16,[0]),check(t,s[0]==16)])
    assert ask(stmt).status=='constant' and int(ask(stmt).value)==1
    ordinary=ask(stmt,ws=False)
    assert ordinary.status=='unresolved'
    assert ordinary.reasons==('memory_version_unresolved',)
    assert ordinary.value_attribution_complete and not ordinary.publications


@pytest.mark.parametrize('scope',['shared','local'])
def test_partial_writes_preserve_other_elements_and_query_addresses(scope):
    _,t,_=native();s=t.decl_buffer((3,),'int32',scope=scope)
    stmt=t.SeqStmt([t.BufferStore(s,7,[0]),t.BufferStore(s,11,[1]),t.BufferStore(s,13,[2]),
        check(t,t.And(s[0]==7,s[1]+s[2]==24))])
    result=ask(stmt)
    assert result.status=='constant' and int(result.value)==1


@pytest.mark.parametrize('mode',['unknown_index','effect','offset_view'])
def test_memory_lookup_does_not_cross_unresolved_storage_changes(mode):
    _,t,_=native();s=t.decl_buffer((2,),'int32',scope='shared');i=t.Var('i','int32')
    middle=[t.BufferStore(s,9,[i])] if mode=='unknown_index' else [t.Evaluate(t.call_extern('int32','change',s.data))] if mode=='effect' else []
    view=t.decl_buffer((2,),'int32',scope='shared',data=s.data,elem_offset=1) if mode=='offset_view' else s
    result=ask(t.SeqStmt([t.BufferStore(s,7,[0]),*middle,check(t,view[0]==7)]))
    assert result.status=='unresolved'


def test_supplied_input_values_feed_demanded_loop_state():
    _,t,Context=native();s=t.decl_buffer((9,),'int32',scope='shared');a=t.decl_buffer((8,),'int32');k=t.Var('k','int32')
    context=Context({});context.contents[a.data]=((8,),tuple(range(1,9)));context.content_views[a.data]=a
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,8,t.ForKind.SERIAL,
        t.BufferStore(s,s[k]+a[k],[k+1])),check(t,s[8]==36)])
    result=ask(stmt,context=context)
    assert result.status=='constant' and int(result.value)==1
    assert any(x.kind.startswith('ws_demand') for x in result.loop_summaries)


@pytest.mark.parametrize('count',[0,1,4])
def test_nonlinear_state_nonzero_loop_minimum(count):
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='shared');k=t.Var('k','int32')
    expected=1
    for i in range(3,3+count):expected*=i
    stmt=t.SeqStmt([t.BufferStore(s,1,[0]),t.For(k,3,count,t.ForKind.SERIAL,
        t.BufferStore(s,s[0]*k,[0])),check(t,s[0]==expected)])
    result=ask(stmt)
    assert result.status=='constant' and int(result.value)==1


@pytest.mark.parametrize('start',[0,3])
def test_nested_same_cell_counter_keeps_symbolic_current_round(start):
    tvm,t,_=native();s=t.decl_buffer((1,),'int32',scope='local.var')
    w,k=t.Var('w','int32'),t.Var('k','int32')
    inner=t.For(k,start,64,t.ForKind.SERIAL,t.SeqStmt([
        check(t,s[0] == w*64+k-start),t.BufferStore(s,s[0]+1,[0])]))
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(w,0,8,t.ForKind.SERIAL,inner)])
    result=ask(stmt)
    assert result.status in ('constant','symbolic'),result.reasons
    for outer,current in ((0,start),(3,start+17),(7,start+63)):
        assert int(tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(result.value,
            {w:t.IntImm('int32',outer),k:t.IntImm('int32',current)})))==1


def test_historical_counter_query_respects_numeric_current_round():
    _,t,Context=native();s=t.decl_buffer((1,),'int32',scope='local.var');k=t.Var('k','int32')
    context=Context({});context.fixed_coordinates[k]=t.IntImm('int32',50)
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,3,64,t.ForKind.SERIAL,t.SeqStmt([
        check(t,s[0]==47),t.BufferStore(s,s[0]+1,[0])]))])
    result=ask(stmt,context=context)
    assert result.status=='constant' and int(result.value)==1


def test_final_constant_overwrite_does_not_demand_earlier_runtime_values():
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='local.var');a=t.decl_buffer((64,),'int32');k=t.Var('k','int32')
    update=t.IfThenElse(k<63,t.BufferStore(s,a[k],[0]),t.BufferStore(s,17,[0]))
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,64,t.ForKind.SERIAL,update),check(t,s[0]==17)])
    result=ask(stmt)
    assert result.status=='constant' and int(result.value)==1


def test_finite_table_checks_last_value_before_affine_compaction():
    tvm,t,_=native();s=t.decl_buffer((1,),'int32',scope='local.var');k=t.Var('k','int32')
    update=t.BufferStore(s,s[0]+t.Select(k==3,11,1),[0])
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,5,t.ForKind.SERIAL,
        t.SeqStmt([check(t,s[0]==t.Select(k<4,k,14)),update]))])
    result=ask(stmt)
    assert result.status in ('constant','symbolic'),result.reasons
    for i in range(5):
        assert int(tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(result.value,
            {k:t.IntImm('int32',i)})))==1


def test_narrow_integer_table_does_not_construct_out_of_range_offsets():
    _,t,_=native();s=t.decl_buffer((1,),'int8',scope='local.var');k=t.Var('k','int32')
    stmt=t.SeqStmt([t.BufferStore(s,t.IntImm('int8',0),[0]),t.For(k,0,130,t.ForKind.SERIAL,
        t.SeqStmt([check(t,s[0]==t.IntImm('int8',0)),t.BufferStore(s,t.IntImm('int8',0),[0])]))])
    result=ask(stmt)
    assert result.status=='constant' and int(result.value)==1


def test_target_address_is_frozen_at_use_while_writer_iteration_moves_back():
    _,t,Context=native();s=t.decl_buffer((5,),'int32',scope='shared');k=t.Var('k','int32')
    context=Context({});context.fixed_coordinates[k]=t.IntImm('int32',3)
    loop=t.For(k,1,4,t.ForKind.SERIAL,t.SeqStmt([
        check(t,s[k-1]==3),t.BufferStore(s,s[k-1]+k,[k])]))
    result=ask(t.SeqStmt([t.BufferStore(s,0,[0]),loop]),context=context)
    assert result.status=='constant' and int(result.value)==1


@pytest.mark.parametrize('after',[False,True])
def test_symbolic_body_state_preserves_current_coordinate(after):
    tvm,t,_=native();s=t.decl_buffer((1,),'int32',scope='shared');k=t.Var('k','int32')
    update=t.BufferStore(s,s[0]*2,[0]);query=check(t,s[0]==8)
    body=t.SeqStmt([update,query] if after else [query,update])
    result=ask(t.SeqStmt([t.BufferStore(s,1,[0]),t.For(k,0,4,t.ForKind.SERIAL,body)]))
    assert result.status=='symbolic'
    for i in range(4):
        value=tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(result.value,{k:t.IntImm('int32',i)}))
        assert int(value)==int(2**(i+int(after))==8)


def test_previous_overwrite_uses_current_path_without_requiring_uninitialized_entry():
    tvm,t,_=native();s=t.decl_buffer((1,),'int32',scope='local.var');k=t.Var('k','int32')
    stmt=t.For(k,0,128,t.ForKind.SERIAL,t.SeqStmt([
        t.IfThenElse(k>0,check(t,s[0] == (k-1)%4),None),t.BufferStore(s,k%4,[0])]))
    result=ask(stmt,assumptions=(k>0,))
    assert result.status in ('constant','symbolic')
    for i in range(1,128):
        assert int(tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(result.value,{k:t.IntImm('int32',i)})))==1
    assert any(x.kind=='ws_previous_iteration_overwrite' for x in result.loop_summaries)
    assert ask(stmt).status=='unresolved'
    assert ask(stmt,ws=False,assumptions=(k>0,)).status=='unresolved'


def test_previous_overwrite_does_not_use_current_condition_for_historical_rhs():
    tvm,t,_=native();s=t.decl_buffer((1,),'int32',scope='local.var');k=t.Var('k','int32')
    stmt=t.For(k,0,4,t.ForKind.SERIAL,t.SeqStmt([
        t.IfThenElse(k>0,check(t,s[0] == t.Select(k==1,10,20)),None),
        t.BufferStore(s,t.Select(k==0,10,20),[0])]))
    result=ask(stmt,assumptions=(k>0,))
    assert result.status in ('constant','symbolic')
    for i in range(1,4):
        assert int(tvm.arith.Analyzer().simplify(t.stmt_functor.substitute(result.value,{k:t.IntImm('int32',i)})))==1


@pytest.mark.parametrize('reverse',[False,True])
def test_current_body_memo_cannot_initialize_historical_state(reverse):
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='local.var')
    r=t.decl_buffer((1,),'int32',scope='local.var');k=t.Var('k','int32')
    value=r[0]+s[0] if reverse else s[0]+r[0]
    stmt=t.For(k,0,4,t.ForKind.SERIAL,t.SeqStmt([
        t.IfThenElse(k>0,check(t,value==2*k-3),None),
        t.BufferStore(r,s[0],[0]),t.BufferStore(s,k,[0])]))
    # At k=1, R still comes from the uninitialized entry S. A current-use
    # proof for S(k-1) must not be reused while tracing historical R's RHS.
    result=ask(stmt,assumptions=(k>0,))
    assert result.status=='unresolved'


def test_unknown_runtime_rhs_is_retained_and_unrelated_computation_is_not_executed():
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='shared');a=t.decl_buffer((1,),'int32');k=t.Var('k','int32')
    def program(rhs):
        return t.SeqStmt([t.BufferStore(s,1,[0]),t.For(k,0,3,t.ForKind.SERIAL,t.SeqStmt([
            t.Evaluate(t.call_extern('int32','unrelated_gpu_work')),t.BufferStore(s,rhs,[0])])),check(t,s[0]==8)])
    exact=ask(program(s[0]*2));unknown=ask(program(s[0]+a[0]))
    assert exact.status=='constant' and int(exact.value)==1
    assert unknown.status in ('runtime','unresolved')


def test_large_expansion_is_reported_without_changing_the_structure():
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='shared');k=t.Var('k','int32')
    stmt=t.SeqStmt([t.BufferStore(s,1,[0]),t.For(k,0,1000000,t.ForKind.SERIAL,
        t.BufferStore(s,s[0]*2,[0])),check(t,s[0]==0)])
    result=ask(stmt)
    assert result.status=='unresolved'
    assert any('budget' in x for x in result.reasons)


@pytest.mark.parametrize('reverse',[False,True])
def test_element_cache_identity_is_independent_of_read_order(reverse):
    _,t,_=native();s=t.decl_buffer((2,),'int32',scope='shared')
    terms=[s[0]*10,s[1]]
    if reverse:terms.reverse()
    result=ask(t.SeqStmt([t.BufferStore(s,2,[0]),t.BufferStore(s,7,[1]),check(t,sum(terms)==27)]))
    assert result.status=='constant' and int(result.value)==1


def test_private_scalar_fast_path_keeps_its_element_address_check():
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='local.var')
    result=ask(t.SeqStmt([t.BufferStore(s,7,[0]),check(t,s[1]==7)]))
    assert result.status=='unresolved' and 'private_cell_index_unresolved' in result.reasons


def test_writer_operand_effect_is_the_preceding_memory_version():
    _,t,_=native();s=t.decl_buffer((2,),'int32',scope='shared')
    stmt=t.SeqStmt([t.BufferStore(s,7,[0]),
        t.BufferStore(s,t.call_extern('int32','change_other_elements',s.data),[1]),check(t,s[0]==7)])
    result=ask(stmt)
    assert result.status=='unresolved' and 'definition_rule_unavailable:effect' in result.reasons


@pytest.mark.parametrize('fixed',[False,True])
def test_thread_zero_selection_does_not_prove_shared_publication(fixed):
    tvm,t,Context=native();s=t.decl_buffer((1,),'int32',scope='shared');tx=t.Var('tx','int32')
    iv=t.IterVar(tvm.ir.Range(0,32),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    body=t.SeqStmt([t.IfThenElse(tx==0,t.BufferStore(s,16,[0]),None),check(t,s[0]==16)])
    context=Context({})
    if fixed:context.fixed_coordinates[tx]=t.IntImm('int32',0)
    result=ask(t.AttrStmt(iv,'thread_extent',32,body),context=context)
    assert result.status=='unresolved' and 'memory_thread_publication_unresolved' in result.reasons


def test_current_loop_condition_cannot_select_a_historical_branch():
    _,t,Context=native();s=t.decl_buffer((1,),'int32',scope='shared');k=t.Var('k','int32')
    body=t.SeqStmt([t.IfThenElse(k>0,t.BufferStore(s,s[0]*2,[0]),t.BufferStore(s,3,[0])),
                   check(t,s[0]==12)])
    context=Context({});context.fixed_coordinates[k]=t.IntImm('int32',2)
    result=ask(t.SeqStmt([t.BufferStore(s,0,[0]),t.For(k,0,3,t.ForKind.SERIAL,body)]),
               context=context,assumptions=(k>0,))
    assert result.status=='constant' and int(result.value)==1


def test_nested_finite_state_uses_distinct_coordinate_bindings():
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='shared');j=t.Var('j','int32');k=t.Var('k','int32')
    body=t.For(k,0,j+1,t.ForKind.SERIAL,t.BufferStore(s,s[0]*2,[0]))
    stmt=t.SeqStmt([t.BufferStore(s,1,[0]),t.For(j,0,3,t.ForKind.SERIAL,body),check(t,s[0]==64)])
    result=ask(stmt)
    assert result.status=='constant' and int(result.value)==1


def test_recursive_budget_is_local_and_does_not_overflow_python():
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='shared');k=t.Var('k','int32')
    stmt=t.SeqStmt([t.BufferStore(s,1,[0]),t.For(k,0,100,t.ForKind.SERIAL,
        t.BufferStore(s,s[0]*2,[0])),check(t,s[0]==0)])
    result=ask(stmt)
    assert result.status=='unresolved' and 'ws_memory_expansion_budget' in result.reasons
    assert len(str(result.value))<100


def test_incomplete_symbolic_state_table_stops_without_partial_expression_growth():
    _,t,_=native();s=t.decl_buffer((1,),'int32',scope='shared');k=t.Var('k','int32');p=t.Var('p','int32')
    update=t.IfThenElse(p>k,t.BufferStore(s,s[0]*2,[0]),t.BufferStore(s,s[0]+1,[0]))
    body=t.SeqStmt([update,check(t,s[0]>1)])
    result=ask(t.SeqStmt([t.BufferStore(s,1,[0]),t.For(k,0,100,t.ForKind.SERIAL,body)]))
    assert result.status=='unresolved' and 'ws_memory_loop_value_unresolved' in result.reasons
    assert len(str(result.value))<200
    assert result.definition_ids and result.reference_ids and result.coordinate_ids


def test_symbolic_input_state_has_an_expression_size_budget():
    _,t,Context=native();s=t.decl_buffer((1,),'int32',scope='shared')
    k=t.Var('k','int32');p=t.Var('p','int32');context=Context({});context.input_symbols.add(p)
    update=t.IfThenElse(p>k,t.BufferStore(s,s[0]*2,[0]),t.BufferStore(s,s[0]+1,[0]))
    result=ask(t.SeqStmt([t.BufferStore(s,1,[0]),t.For(k,0,100,t.ForKind.SERIAL,
        t.SeqStmt([update,check(t,s[0]>1)]))]),context=context)
    assert result.status=='unresolved' and 'ws_memory_expression_budget' in result.reasons
    assert len(str(result.value))<200 and result.definition_ids


def test_historical_private_state_is_not_replaced_by_current_fixed_coordinate():
    _,t,Context=native();s=t.decl_buffer((1,),'int32',scope='shared')
    x=t.decl_buffer((1,),'int32',scope='local.var');k=t.Var('k','int32')
    body=t.SeqStmt([check(t,s[0]==3),t.BufferStore(s,s[0]+x[0],[0]),t.BufferStore(x,x[0]+1,[0])])
    stmt=t.SeqStmt([t.BufferStore(s,0,[0]),t.BufferStore(x,0,[0]),t.For(k,0,4,t.ForKind.SERIAL,body)])
    context=Context({});context.fixed_coordinates[k]=t.IntImm('int32',3)
    result=ask(stmt,context=context)
    assert result.status=='constant' and int(result.value)==1


def test_demanded_values_reach_ws_structure_loop_headers():
    from test_ws_structure import fixture
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    _,t,_=native();source=fixture()
    s=t.decl_buffer((3,),'int32',scope='shared');k=t.Var('setup','int32')
    first=source.body.seq[0];main=first.then_case.seq[1]
    main=t.For(main.loop_var,0,s[2],main.kind,main.body)
    body=t.SeqStmt([t.BufferStore(s,0,[0]),
        t.For(k,0,2,t.ForKind.SERIAL,t.BufferStore(s,s[k]+1,[k+1])),main])
    first=t.IfThenElse(first.condition,body,None)
    marked=t.AttrStmt(source.node.var,WS_SCOPE_ATTRIBUTE,1,t.SeqStmt([first,*list(source.body.seq)[1:]]))
    result=analyze_structure(t.AttrStmt(source.node,'thread_extent',256,marked))
    loops=[n for n in walk_structure(result.normalized_root) if n.loop and n.loop.variable.same_as(main.loop_var)]
    assert loops and all(n.loop.numeric_extent==2 for n in loops if not n.context.empty)
