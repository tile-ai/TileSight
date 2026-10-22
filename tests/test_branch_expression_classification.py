"""Pure calls inherit operands; their spelling does not imply runtime data."""
import pytest
from conftest import needs_tilelang
from tilesight_for_tilelang.semantics.contracts import LoopDomain, ScopedExpr, SourceRef
from tilesight_for_tilelang.semantics.scoped_context import classify_branch_expression

pytestmark = needs_tilelang


def expression(value):
    return ScopedExpr(value, value, SourceRef(('condition',)), status='symbolic')


@pytest.mark.parametrize('tag,expected', [('threadIdx.x', 'participant_partition'), ('blockIdx.x', 'uniform')])
def test_pure_call_uses_physical_coordinate_kind(tag, expected):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    t = tvm.tirx
    coordinate = t.Var('coordinate', 'int32')
    axis = t.IterVar(tvm.ir.Range(0, 128), coordinate, t.IterVar.ThreadIndex, tag)
    condition = t.bitwise_and(coordinate, 31) == 0
    result = analyze_structure(t.AttrStmt(axis, 'thread_extent', 128,
        t.IfThenElse(condition, t.Evaluate(1), t.Evaluate(2))))
    branch = next(n.branch for n in walk_structure(result.normalized_root) if n.branch)
    assert branch.classification == expected
    assert not result.issues
    assert 'coordinate' in str(branch.condition.value)


def test_bitwise_boolean_and_symbolic_shift_are_uniform_without_evaluating_loop():
    from tilelang import tvm
    t = tvm.tirx
    bx, n, d = [t.Var(name, 'int32') for name in ('bx', 'n', 'd')]
    assert classify_branch_expression(expression(t.bitwise_and(bx >= 1, bx < 127)), ()) == 'uniform'
    assert classify_branch_expression(expression(n < t.shift_right(32, d + 1)), ()) == 'uniform'


def test_pure_call_with_runtime_buffer_operand_remains_unresolved():
    from tilelang import tvm
    t = tvm.tirx
    buf = t.decl_buffer((1,), 'int32', name='input')
    value = t.shift_right(t.BufferLoad(buf, [0]), 1) > 0
    assert classify_branch_expression(expression(value), ()) == 'unresolved'


@pytest.mark.parametrize('call_kind', ['unknown', 'collective'])
def test_runtime_alias_wrapped_in_pure_arithmetic_is_not_uniform(call_kind):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure_pass import analyze_structure, walk_structure
    t = tvm.tirx
    v, alias = t.Var('v', 'int32'), t.Var('alias', 'int32')
    call = (t.call_extern('int32', 'unknown_value') if call_kind == 'unknown' else
            t.Call('int32', tvm.ir.Op.get('tl.shfl_xor_sync'),
                   [t.IntImm('uint32', 0xffffffff), t.IntImm('int32', 1),
                    t.IntImm('int32', 1), t.IntImm('int32', 31)]))
    result = analyze_structure(t.SeqStmt([t.Bind(v, call), t.Bind(alias, v + 1),
        t.IfThenElse(t.bitwise_and(alias, 31) == 0, t.Evaluate(1), t.Evaluate(2))]))
    branch = next(n.branch for n in walk_structure(result.normalized_root) if n.branch)
    assert branch.classification == ('unresolved' if call_kind == 'unknown' else 'runtime')
    assert branch.condition.value is None
    assert bool(result.issues) == (call_kind == 'unknown')


def test_call_annotations_keep_runtime_or_thread_dependencies():
    from tilelang import tvm
    t = tvm.tirx
    tx = t.Var('tx', 'int32')
    scope = SourceRef(('axis',))
    axis = LoopDomain(scope, tx, expression(0), expression(32), 'thread', 'threadIdx.x')
    buf = t.decl_buffer((1,), 'int32', name='input')
    for metadata, expected in [(tx, 'participant_partition'), (t.BufferLoad(buf, [0]), 'unresolved')]:
        call = t.Call('int32', tvm.ir.Op.get('tirx.shift_right'), [t.IntImm('int32', 32), t.IntImm('int32', 1)],
                      annotations={'dependency': metadata})
        assert classify_branch_expression(expression(call), (axis,)) == expected
