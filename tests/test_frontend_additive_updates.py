"""Counter summaries normalize addition without changing subtraction semantics."""
import pytest
from conftest import needs_tilelang

pytestmark = needs_tilelang


@pytest.mark.parametrize('form', ['x_plus_c', 'c_plus_x', 'x_minus_c', 'c_minus_x'])
@pytest.mark.parametrize('separate', [False, True])
def test_counter_header_and_exit_share_additive_update_rule(form, separate):
    from test_frontend_s3 import api, analyze
    from tilesight_for_tilelang.frontend.scenarios import select_scenarios
    from tilesight_for_tilelang.frontend.query import Query
    tvm,t=api()
    tx,k=t.Var('tx','int32'),t.Var('k','int32')
    g=t.decl_buffer((1,),'int32',name='g',scope='local.var')
    out=t.decl_buffer((8,),'int32',name='out')
    updates={'x_plus_c':g[0]+64,'c_plus_x':64+g[0], 'x_minus_c':g[0]-64,'c_minus_x':64-g[0]}
    init=t.BufferStore(g,0,[0])
    loop=t.For(k,0,7,t.ForKind.SERIAL,t.SeqStmt([
        t.BufferStore(out,g[0],[k]),t.BufferStore(g,updates[form],[0])]))
    body=t.SeqStmt([loop,t.BufferStore(out,g[0],[7])])
    body=(t.SeqStmt([t.IfThenElse(tx<32,init,None),t.IfThenElse(tx<32,body,None)]) if separate
          else t.IfThenElse(tx<32,t.SeqStmt([init,body]),None))
    iv=t.IterVar(tvm.ir.Range(0,64),tx,t.IterVar.ThreadIndex,'threadIdx.x')
    m=select_scenarios(analyze(t.AttrStmt(iv,'thread_extent',64,body),(out,)))
    stores=[o for o in m.operations.values() if o.semantics['opcode']=='buffer_store'
            and any(p.role=='address' and 'out[' in str(m.expressions[p.expr_ref].raw) for p in o.operands)]
    assert len(stores)==2
    q=Query(m)
    for op,expected in zip(stores, [k*64, t.IntImm('int32',448)]):
        fact=next(p.resolved_value for p in op.operands if p.operand_id.endswith('/value'))
        if form=='c_minus_x':
            assert fact.state=='unresolved'
        else:
            sign=-1 if form=='x_minus_c' else 1
            assert fact.state=='known'
            assert q.analyzer(m.contexts[op.execution_context_ref]).can_prove(fact.value==sign*expected)
