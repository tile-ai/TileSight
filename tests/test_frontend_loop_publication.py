"""Loop entry selection and shared publication must use the same evidence."""
import pytest

from conftest import needs_tilelang
from test_frontend_s3 import api, analyze, stores
from test_frontend_call_effects import intrin
from tilesight_for_tilelang.frontend.query import Query

pytestmark = needs_tilelang


def model(lower, *, initial_sync=True, read_after_write=False, disjoint_write=False):
    tvm, t = api()
    tx, k = t.Var('tx', 'int32'), t.Var('k', 'int32')
    state = t.decl_buffer((2,), 'int32', name='state', scope='shared')
    out = t.decl_buffer((4, 32), 'int32', name='out')
    sync = lambda: t.Evaluate(intrin(t, 'int32', 'tirx.tvm_storage_sync', 'shared'))
    read = t.BufferStore(out, state[0], [k-lower, tx])
    write = t.IfThenElse(tx == 0, t.BufferStore(state, k+10, [0]), None)
    body = [write, sync(), read] if read_after_write else [read, write, sync()]
    if disjoint_write:
        body.insert(0, t.BufferStore(state, 99, [1]))
    prefix = [t.IfThenElse(tx == 0, t.BufferStore(state, 7, [0]), None)]
    if initial_sync:
        prefix.append(sync())
    prefix.append(t.For(k, lower, 4, t.ForKind.SERIAL, t.SeqStmt(body)))
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    m = analyze(t.AttrStmt(iv, 'thread_extent', 32, t.SeqStmt(prefix)), (out,))
    op = next(o for o in stores(m) if any(
        p.operand_id.endswith('/value') and m.expressions[p.expr_ref].opcode == 'BufferLoad'
        for p in o.operands))
    ref = next(p.expr_ref for p in op.operands if p.operand_id.endswith('/value'))
    ctx = m.contexts[op.execution_context_ref]
    axis = next(a['axis_id'] for a in ctx.axes if a['kind'] == 'temporal_loop')
    return Query(m), ref, ctx, axis


@pytest.mark.parametrize('lower', [0, 3])
@pytest.mark.parametrize('disjoint_write', [False, True])
def test_shared_first_iteration_reads_published_entry(lower, disjoint_write):
    q, ref, ctx, axis = model(lower, disjoint_write=disjoint_write)
    first = q.resolve(ref, q.session.bound_context(ctx, {axis: lower}))
    assert first.state == 'known' and int(first.value) == 7, first


@pytest.mark.parametrize('iteration', [None, 1, 3])
def test_carried_or_unknown_round_must_not_reuse_entry_publication(iteration):
    q, ref, ctx, axis = model(0)
    state = ctx if iteration is None else q.session.bound_context(ctx, {axis: iteration})
    header = state.memory_env[q.m.expressions[ref].storage_ref]
    assert q.m.definitions[header].kind == 'loop_header'
    entry = q.m.definitions[header].input_refs[0]
    from tilesight_for_tilelang.frontend.queries.access import publication_reaches
    assert not publication_reaches(q, entry, ref, state)


def test_first_iteration_does_not_invent_missing_publication():
    q, ref, ctx, axis = model(0, initial_sync=False)
    assert q.resolve(ref, q.session.bound_context(ctx, {axis: 0})).state == 'unresolved'


@pytest.mark.xfail(strict=True, reason='Shared previous-iteration publication projection is not implemented')
@pytest.mark.parametrize('iteration', [1, 3])
def test_loop_header_reads_previous_round_published_overwrite(iteration):
    q, ref, ctx, axis = model(0)
    result = q.resolve(ref, q.session.bound_context(ctx, {axis: iteration}))
    # The backedge publishes k+10. Reading before this round's overwrite must
    # give (k-1)+10, not entry value 7 or the current round's k+10.
    assert result.state == 'known' and int(result.value) == iteration+9, result


@pytest.mark.parametrize('iteration', [0, 1, 3])
def test_each_round_reads_its_own_completed_publication(iteration):
    q, ref, ctx, axis = model(0, read_after_write=True)
    result = q.resolve(ref, q.session.bound_context(ctx, {axis: iteration}))
    assert result.state == 'known' and int(result.value) == iteration+10, result
