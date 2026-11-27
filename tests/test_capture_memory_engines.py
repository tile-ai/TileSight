from types import SimpleNamespace as S
import pytest

tvm = pytest.importorskip('tilelang').tvm
t = tvm.tirx
from tilesight_for_tilelang.capture_memory_engines import global_read_engines


def copy(source):
    dst = t.decl_buffer((64,), 'float16', scope='shared')
    pointer = lambda buffer, mask: t.call_intrin('handle', tvm.ir.Op.get('tl.access_ptr'), buffer[0], 1, mask)
    return t.Evaluate(t.call_intrin('handle', tvm.ir.Op.get('tl.ptx_cp_async'), pointer(dst, 2), pointer(source, 1), 1, True))


def module(*statements):
    body = statements[0] if len(statements) == 1 else t.SeqStmt(list(statements))
    return tvm.IRModule({'main': t.PrimFunc([], body)})


def test_only_actual_async_sources_are_classified():
    b = t.decl_buffer((64,), 'float16', name='input')
    facts = global_read_engines(module(copy(b)))
    assert len(facts) == 1 and facts[0].storage.same_as(b.data)
    assert not global_read_engines(module(t.Evaluate(b[0])))


def test_mixed_reads_and_pointer_escape_decline_the_storage_fact():
    b = t.decl_buffer((64,), 'float16')
    assert not global_read_engines(module(copy(b), t.Evaluate(b[1])))
    assert not global_read_engines(module(copy(b), t.Evaluate(t.call_extern('int32', 'opaque', b.data))))
    alias = t.decl_buffer((32,), 'float16', data=b.data)
    assert not global_read_engines(module(copy(b), t.Evaluate(alias[0])))


def test_equal_names_do_not_alias_and_native_transport_keeps_identity(tmp_path):
    from tilesight_for_tilelang.frontend.s4_deadline import dump, load
    from tilesight_for_tilelang.frontend.work.memory_traits import global_read_engine
    b = t.decl_buffer((64,), 'float16', name='input')
    other = t.decl_buffer((64,), 'float16', name='input')
    facts = global_read_engines(module(copy(b), t.Evaluate(other[0])))
    assert len(facts) == 1
    m = S(expressions={'e': S(raw=b[0])}, source_operations={'s': {'expr_ref': 'e'}}, global_read_engines=facts)
    op = S(semantics={'opcode': 'buffer_load'}, source_id='s')
    assert global_read_engine(op, m) == 'cp_async'
    dump((op, m), tmp_path/'facts.bin')
    assert global_read_engine(*load(tmp_path/'facts.bin')) == 'cp_async'
    m.expressions['e'].raw = other[0]
    assert global_read_engine(op, m) is None
