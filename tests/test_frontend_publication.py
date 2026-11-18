"""S3 publication visibility and cluster coordinates, not dependency solving."""
import pytest
from conftest import needs_tilelang
from test_frontend_s3 import api, stores, value
from test_frontend_s4 import run
from tilesight_for_tilelang.frontend import analyze_s3

pytestmark = needs_tilelang


def setup():
    tvm, t = api()
    tx = t.Var('tx', 'int32')
    shared = t.decl_buffer((8,), 'float32', name='shared', scope='shared')
    out = t.decl_buffer((32,), 'float32', name='out')
    iv = t.IterVar(tvm.ir.Range(0, 32), tx, t.IterVar.ThreadIndex, 'threadIdx.x')
    sync = t.Evaluate(t.call_intrin('int32', 'tirx.tvm_storage_sync', 'shared'))
    return tvm, t, tx, shared, out, iv, sync


def test_shared_broadcast_uses_writer_identity_not_consumer_thread():
    tvm, t, tx, s, out, iv, sync = setup()
    body = t.SeqStmt([t.IfThenElse(tx == 0, t.BufferStore(s, t.Cast('float32', tx + 7), [0]), None),
                     sync, t.BufferStore(out, s[0], [tx])])
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    f = value(stores(m)[-1])
    assert f.state == 'known' and float(f.value) == 7
    assert any(d.kind == 'publication' for d in m.definitions.values())


def test_published_unknown_numeric_data_selects_branch_without_thread_filter():
    tvm, t, tx, s, out, iv, sync = setup()
    data = t.decl_buffer((8,), 'float32', name='data')
    body = t.SeqStmt([t.IfThenElse(tx % 4 == 0, t.BufferStore(s, data[tx // 4], [tx // 4]), None),
        sync, t.IfThenElse(s[3] > 0, t.BufferStore(out, t.const(1, 'float32'), [tx]), None)])
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (data, out))
    assert any(s['policy'] == 'modeled_first' for s in m.selections.values())
    assert all(not d.publication or d.publication['scope'] == 'CTA' for d in m.definitions.values())


def test_consumer_index_reintroduces_its_own_thread_dependency():
    tvm, t, tx, s, out, iv, sync = setup()
    body = t.SeqStmt([t.IfThenElse(tx < 8, t.BufferStore(s, t.Cast('float32', tx), [tx]), None),
        sync, t.IfThenElse(s[tx % 8] < 4, t.BufferStore(out, t.const(1, 'float32'), [tx]), None)])
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    branch = [n for n in m.nodes.values() if n.kind == 'branch'][-1]
    assert branch.attributes['source_branch_classification'] == 'participant_filter'


def test_consumer_selecting_different_constants_keeps_thread_dependency():
    tvm, t, tx, s, out, iv, sync = setup()
    body = t.SeqStmt([t.IfThenElse(tx == 0, t.SeqStmt([
        t.BufferStore(s, t.const(0, 'float32'), [0]), t.BufferStore(s, t.const(1, 'float32'), [1])]), None),
        sync, t.IfThenElse(s[tx % 2] == 0, t.BufferStore(out, t.const(1, 'float32'), [tx]), None)])
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    assert any(s['policy'] == 'ignore_unresolved_condition' for s in m.selections.values())
    assert [n for n in m.nodes.values() if n.kind == 'branch'][-1].attributes['source_branch_classification'] == 'participant_filter'


@pytest.mark.parametrize('pattern', ['no_sync', 'conditional_sync', 'partial', 'competing', 'after_sync', 'sibling', 'parallel', 'view_alias', 'overlapping_stride', 'loop_future'])
def test_unproved_publications_do_not_invent_a_value(pattern):
    tvm, t, tx, s, out, iv, sync = setup()
    i = t.Var('i', 'int32')
    write = t.IfThenElse(tx == 0, t.BufferStore(s, t.const(1, 'float32'), [0]), None)
    read = t.BufferStore(out, s[0], [tx])
    if pattern == 'no_sync':
        body = t.SeqStmt([write, read])
    elif pattern == 'conditional_sync':
        body = t.SeqStmt([write, t.IfThenElse(tx == 0, sync, None), read])
    elif pattern == 'partial':
        body = t.SeqStmt([write, sync, t.BufferStore(out, s[1], [tx])])
    elif pattern == 'competing':
        body = t.SeqStmt([t.BufferStore(s, t.Cast('float32', tx), [0]), sync, read])
    elif pattern == 'after_sync':
        body = t.SeqStmt([write, sync, t.IfThenElse(tx == 0, t.BufferStore(s, t.const(2, 'float32'), [0]), None),
                         t.IfThenElse(tx == 1, read, None)])
    elif pattern == 'sibling':
        body = t.SeqStmt([write, sync, t.IfThenElse(tx == 0, t.BufferStore(s, t.const(2, 'float32'), [0]), read)])
    elif pattern == 'parallel':
        body = t.SeqStmt([t.IfThenElse(tx == 0,
            t.For(i, 0, 2, t.ForKind.PARALLEL, t.BufferStore(s, t.Cast('float32', i), [0])), None), sync, read])
    elif pattern == 'view_alias':
        alias = t.decl_buffer((8,), 'float32', name='alias', scope='shared', data=s.data, elem_offset=1)
        body = t.SeqStmt([t.IfThenElse(tx == 0, t.SeqStmt([
            t.BufferStore(s, t.const(1, 'float32'), [1]), t.BufferStore(alias, t.const(2, 'float32'), [0])]), None),
            sync, t.BufferStore(out, s[1], [tx])])
    elif pattern == 'overlapping_stride':
        alias = t.decl_buffer((2,), 'float32', name='alias', scope='shared', strides=[0])
        body = t.SeqStmt([t.IfThenElse(tx == 0, t.SeqStmt([
            t.BufferStore(alias, t.const(1, 'float32'), [0]), t.BufferStore(alias, t.const(2, 'float32'), [1])]), None),
            sync, t.BufferStore(out, alias[0], [tx])])
    else:
        body = t.For(i, 0, 2, t.ForKind.SERIAL, t.SeqStmt([sync, read, write]))
    m = analyze_s3(t.PrimFunc([out.data], t.AttrStmt(iv, 'thread_extent', 32, body), buffer_map={out.data: out}))
    target = next(o for o in reversed(stores(m)) if m.expressions[next(p.expr_ref for p in o.operands if p.role == 'address')].storage_ref == next(sid for sid, v in m.storages.items() if v['name'] == 'out'))
    assert value(target).state == 'unresolved'


def test_completed_serial_writes_publish_without_cloning_operations():
    tvm, t, tx, s, out, iv, sync = setup()
    i = t.Var('i', 'int32')
    body = t.SeqStmt([t.IfThenElse(tx == 0, t.For(i, 0, 8, t.ForKind.SERIAL,
        t.BufferStore(s, t.Cast('float32', i), [i])), None), sync, t.BufferStore(out, s[3], [tx])])
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    assert float(value(stores(m)[-1]).value) == 3
    assert sum(n.kind == 'loop' for n in m.nodes.values()) == 1


def test_cluster_rank_is_coordinate_and_sync_keeps_local_scalar_values():
    tvm, t = api()
    bx = t.Var('bx', 'int32')
    out = t.decl_buffer((8,), 'int32', name='out')
    rank = t.call_intrin('int32', tvm.ir.Op.get('tl.block_rank_in_cluster'))
    body = t.IfThenElse(rank < 4, t.BufferStore(out, rank, [bx]), None)
    block = t.SBlock([], [], [], 'test', body, annotations={'cluster_dims': [4, 1, 1]})
    iv = t.IterVar(tvm.ir.Range(0, 8), bx, t.IterVar.ThreadIndex, 'blockIdx.x')
    m = run(t.AttrStmt(iv, 'thread_extent', 8, t.SBlockRealize([], True, block)), (out,))
    assert next(iter(m.selections.values()))['edge'] == 'then'
    rank_ops = [o for o in m.operations.values() if o.semantics['opcode'] == 'tl.block_rank_in_cluster']
    assert rank_ops and all(o.semantics['kind'] == 'coordinate' and not o.semantics['effects'] for o in rank_ops)
    assert value(stores(m)[0]).state == 'known'


def test_remote_cluster_read_never_returns_the_local_shared_value():
    tvm, t, tx, s, out, iv, sync = setup()
    remote = t.call_extern('uint32', 'tileops::cluster_load_u32', t.call_intrin('handle', 'tirx.address_of', s[0]), 1)
    body = t.SeqStmt([t.IfThenElse(tx == 0, t.BufferStore(s, t.const(1, 'float32'), [0]), None), sync,
        t.BufferStore(out, t.Cast('float32', remote), [tx])])
    m = run(t.AttrStmt(iv, 'thread_extent', 32, body), (out,))
    assert value(stores(m)[-1]).state == 'unresolved'
    remote_op = next(o for o in m.operations.values() if o.semantics.get('external_symbol') == 'tileops::cluster_load_u32')
    assert remote_op.semantics['effects'] == [(1, 'read')]
    assert remote_op.semantics['remote_memory']['scope'] == 'cluster_shared'
