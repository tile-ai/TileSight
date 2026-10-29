"""Control values, conditional membership and their consumer boundaries."""
import pytest
from conftest import needs_tilelang
pytestmark = needs_tilelang


@pytest.mark.parametrize('scope', ['local', 'local.var'])
@pytest.mark.parametrize('arm', [True, False])
def test_guarded_private_control_uses_reaching_definition(scope, arm):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.expression_index import build_query_index
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
    t = tvm.tirx
    p, k = t.Var('pid', 'int32'), t.Var('ki', 'int32')
    buf = t.decl_buffer((1,), 'int32', name='t_klen', scope=scope)
    cond = p < 8
    body = t.SeqStmt([t.IfThenElse(cond, t.BufferStore(buf, 128, [0]), t.BufferStore(buf, 64, [0])),
        t.For(k, 0, (buf[0]+63)//64, t.ForKind.SERIAL, t.Evaluate(k))])
    tree = extract_structure(body)
    index = build_query_index(tree)
    use = next(u for u in index.uses if u.operand == 'extent')
    request = ExpressionQuery(use.use_id, 'structure', ws_scope=tree.source)
    resolver = ExpressionResolver(index)
    result = resolver.resolve(request, ExpressionContext({}), assumptions=(cond if arm else t.Not(cond),))
    assert result.status == 'constant' and int(result.value) == (2 if arm else 1)
    assert resolver.resolve(request, ExpressionContext({})).status == 'symbolic'


@pytest.mark.parametrize('mode', ['effect', 'view', 'index'])
def test_local_control_does_not_bypass_storage_contract(mode):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.expression_index import build_query_index
    from tilesight_for_tilelang.semantics.expression_query import ExpressionResolver
    from tilesight_for_tilelang.semantics.contracts import ExpressionQuery
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    t=tvm.tirx
    buf=t.decl_buffer((1,), 'int32', name='control', scope='local')
    view=t.decl_buffer((1,), 'int32', data=buf.data, scope='local', elem_offset=1) if mode=='view' else buf
    middle=[t.Evaluate(t.call_extern('int32','change',buf.data))] if mode=='effect' else []
    tree=extract_structure(t.SeqStmt([t.BufferStore(buf,128,[0]), *middle,
        t.IfThenElse(t.BufferLoad(view,[1 if mode=='index' else 0]) == 128,t.Evaluate(1),None)]))
    index=build_query_index(tree)
    use=next(u for u in index.uses if u.operand=='condition')
    result=ExpressionResolver(index).resolve(ExpressionQuery(use.use_id,ws_scope=tree.source),ExpressionContext({}))
    assert result.status=='unresolved'


def test_conditional_arrive_has_exact_lanes_without_guaranteed_occurrence():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.workload.binding import physical_count
    t=tvm.tirx
    tx,k=t.Var('tx','int32'),t.Var('ki','int32')
    bar=t.decl_buffer((2,),'uint64',scope='shared')
    arrive=t.Evaluate(t.call_intrin('handle',tvm.ir.Op.get('tirx.ptx_arrive_barrier'),bar[k%2]))
    body=t.IfThenElse(t.And(tx>=128,tx<256),
        t.For(k,0,8,t.ForKind.SERIAL,t.IfThenElse(k%2==0,t.IfThenElse(tx%32==0,arrive,None),None)),None)
    iv=t.IterVar(tvm.ir.Range(0,384),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    body=t.AttrStmt(tx,WS_SCOPE_ATTRIBUTE,1,body)
    result=analyze_structure(t.AttrStmt(iv,'thread_extent',384,body))
    nodes=[n for n in walk_structure(result.normalized_root) if n.syntax is not None and
           n.syntax.statement.same_as(arrive) and not n.context.empty]
    assert len(nodes)==4
    domains=[n.context.participants for n in nodes]
    assert {d.box.bounds for d in domains}=={((x,x+1),) for x in (128,160,192,224)}
    assert all(d.exact_membership and not d.definite for d in domains)
    assert sum(physical_count(d) for d in domains)==4
    assert all(any('ki' in s for s in d.conditions) for d in domains)

    # Conditional membership must not erase a previous launch on a bypass path.
    from tilesight_for_tilelang.semantics.scheduling_plan.pipeline_participants import IssueFrontier
    from dataclasses import replace
    class Edges:
        def add(self,*args,**kwargs): pass
    frontier=IssueFrontier(Edges())
    domain=domains[0]
    frontier.statement(('before',),('before',),replace(domain,definite=True))
    frontier.statement(('conditional',),('conditional',),domain)
    assert any(exits==('before',) for exits,_ in frontier.records)

    # A real expansion binding may establish that this occurrence never runs.
    from types import SimpleNamespace
    from tilesight_for_tilelang.semantics.participant_domains import specialize_participants
    absent=specialize_participants(nodes[0],(SimpleNamespace(variable=k,actual_value=1),))
    assert absent.empty and physical_count(absent)==0


def test_guarded_control_reaches_selected_ws_and_p1_without_a_branch_choice():
    from tilelang import tvm
    from test_ws_structure import fixture
    from tilesight_for_tilelang.semantics.structure import WS_SCOPE_ATTRIBUTE
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    from tilesight_for_tilelang.semantics.branch_selection import select_branches
    from tilesight_for_tilelang.semantics.scheduling_plan import normalize_execution_structure
    t=tvm.tirx
    source=fixture()
    bx=t.Var('bx','int32')
    bvar=t.IterVar(tvm.ir.Range(0,132),bx,t.IterVar.ThreadIndex,'blockIdx.x')
    buf=t.decl_buffer((1,), 'int32', name='t_klen', scope='local')
    first=source.body.seq[0]
    main=first.then_case.seq[1]
    main=t.For(main.loop_var,0,(buf[0]+63)//64,main.kind,main.body)
    body=t.SeqStmt([t.IfThenElse(bx<8,t.BufferStore(buf,128,[0]),None),
                   t.IfThenElse(bx<8,main,None)])
    first=t.IfThenElse(first.condition,body,None)
    marked=t.AttrStmt(source.node.var,WS_SCOPE_ATTRIBUTE,1,t.SeqStmt([first,*list(source.body.seq)[1:]]))
    raw=analyze_structure(t.AttrStmt(bvar,'thread_extent',132,t.AttrStmt(source.node,'thread_extent',256,marked)))
    selected=select_branches(raw)
    for result in (raw,selected):
        loops=[n for n in walk_structure(result.normalized_root) if n.loop and n.loop.variable.same_as(main.loop_var)]
        assert loops and all(n.loop.numeric_extent==2 for n in loops if not n.context.empty)
    p1=normalize_execution_structure(selected)
    assert p1.ws_scopes
    assert all(l.header.numeric_extent==2 for scope in p1.ws_scopes for l in scope.loops
               if l.header.variable.same_as(main.loop_var))
