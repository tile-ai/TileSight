"""Capturing a data definition is not proving a control value or materialization."""
import pytest

from conftest import needs_tilelang
from test_access_facts import fixture
from test_vocabulary_adapter import collect, nodes, forbid_old_visitor
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.dependencies.domains import capture_value, resolve
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
from tilesight_for_tilelang.semantics.structure import extract_structure

pytestmark = needs_tilelang


@pytest.mark.parametrize("kind", ["arithmetic", "load", "call"])
def test_data_binding_has_one_original_witness_and_alias_parent(kind, monkeypatch):
    from tilelang import tvm
    t, _ = fixture()
    a, b = t.Var("a", "float32"), t.Var("b", "float32")
    buf = t.decl_buffer((4,), "float32", name="input")
    value = {"arithmetic": t.FloatImm("float32", 2) + t.FloatImm("float32", 3),
             "load": t.BufferLoad(buf, [0]),
             "call": t.call_intrin("float32", tvm.ir.Op.get("tirx.exp"), t.FloatImm("float32", 2))}[kind]
    created, original = [], ExpressionContext._definition
    def tracked(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        created.append(result)
        return result
    monkeypatch.setattr(ExpressionContext, "_definition", tracked)
    tree = extract_structure(t.SeqStmt([t.Bind(a, value), t.Bind(b, a), t.Evaluate(b)]))
    root = interpret(tree, lambda n, d: ())
    bindings = [n for n in nodes(root) if n.binding_output]
    assert len(bindings) == len(created) == 2
    assert bindings[0].binding_output.definition is created[0]
    assert bindings[1].binding_output.definition is created[1]
    assert created[1].parents == (created[0],)
    use = next(n for n in nodes(root) if n.kind == "evaluate")
    assert use.domain.expression_context.definitions[b] is created[1]
    # Capture has not broadened the safe integer/control resolver.
    assert resolve(value, root_domain())[1]


@pytest.mark.parametrize("location", ["root", "nested", "annotation", "alias", "annotation_alias"])
def test_unknown_calls_are_not_hidden_by_pure_roots_or_aliases(location):
    from tilelang import tvm
    t, _ = fixture()
    bad = t.call_extern("float32", "unknown_value")
    context = ExpressionContext({})
    if location == "root":
        value = bad
    elif location == "nested":
        value = t.call_intrin("float32", tvm.ir.Op.get("tirx.exp"), bad)
    elif location in ("annotation", "annotation_alias"):
        if location == "annotation_alias":
            alias = t.Var("annotation_alias", "float32")
            context.bind_value(alias, bad)
            bad = alias
        value = t.Call("float32", tvm.ir.Op.get("tirx.exp"), [t.FloatImm("float32", 1)],
                       annotations={"metadata": [bad]})
    else:
        value = t.Var("alias", "float32")
        context.bind_value(value, bad)
    output, reason = capture_value(value, root_domain(context))
    assert output is None and "definition_call_not_value_only" in reason


def test_collective_is_retained_as_effect_not_pure_definition():
    from tilelang import tvm
    t, _ = fixture()
    call = t.call_intrin("float32", tvm.ir.Op.get("tl.shfl_sync"),
        t.IntImm("uint32", 4294967295), t.FloatImm("float32", 1), 0, 32)
    root = interpret(extract_structure(t.Bind(t.Var("x", "float32"), call)), lambda n, d: ())
    assert root.binding_output is None
    assert any("definition_call_not_value_only" in reason for reason in root.gaps)


@pytest.mark.parametrize("kind", ["private", "bounds"])
def test_original_load_requirements_survive_capture(kind):
    t, _ = fixture()
    context = ExpressionContext({})
    if kind == "private":
        buffer = t.decl_buffer((1,), "int32", name="state", scope="local.var")
        value = t.BufferLoad(buffer, [0])
    else:
        buffer = t.decl_buffer((1,), "float32", name="known")
        context.contents[buffer.data] = ((1,), ("fill", 2.0))
        value = t.BufferLoad(buffer, [1])
    output, reason = capture_value(value, root_domain(context))
    assert output is None and "value_not_interpreted" in reason


def test_real_single_consumer_vocabulary_uses_captured_data_definition_once(monkeypatch):
    t, w = fixture()
    i, value = t.Var("i", "int32"), t.Var("value", "float32")
    a, b = [t.decl_buffer((16,), "float32", name=name) for name in ("a", "b")]
    created, original = [], ExpressionContext._definition
    def tracked(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        created.append(result)
        return result
    monkeypatch.setattr(ExpressionContext, "_definition", tracked)
    forbid_old_visitor(w)
    adapter, source = collect(w, t.For(i, 0, 16, t.ForKind.PARALLEL, t.SeqStmt([
        t.Bind(value, t.BufferLoad(a, [i]) * t.FloatImm("float32", 2)),
        t.BufferStore(b, value + t.FloatImm("float32", 1), [i])])))
    binding = next(n for n in nodes(source.root) if n.binding_output)
    assert len(created) == 1 and binding.binding_output.definition is created[0]
    leaf = next(n for n in nodes(source.root) if n.kind == 'store')
    assert [p.kind for p in binding.products] == ["load", "elementwise"]
    assert [p.kind for p in leaf.products] == ["elementwise", "store"]
    # Capture-time multiplication is not reexpanded or fused at the later use.
    assert {name: count for name, count, _ in binding.products[1].ops} == {"mul": 1}
    assert {name: count for name, count, _ in leaf.products[0].ops} == {"add": 1}
    assert leaf.products[0].inputs == (binding.products[1].output,)
    assert binding.products[0].accesses[0].executed_elements == 16
    event = next(e for e in w._events().events if e.source == binding.source)
    assert source.event_for(binding.source, binding.products[1]) is event
    assert len(w._events().original_products[event.event_id]) == 2
    use, = adapter.values.uses
    consumer_key = source.products[id(leaf.products[0])]
    assert use.producer_event == event.event_id and use.product_keys == (consumer_key,)


def test_temporal_binding_preserves_one_trip_coordinate():
    t, _ = fixture()
    k, value = t.Var("k", "int32"), t.Var("value", "float32")
    root = interpret(extract_structure(t.For(k, 5, 1, t.ForKind.SERIAL,
        t.Bind(value, t.Cast("float32", k) + t.FloatImm("float32", 1)))), lambda n, d: ())
    binding = next(n for n in nodes(root) if n.binding_output)
    found = []
    t.stmt_functor.post_order_visit(binding.binding_output.definition.value,
        lambda n: found.append(n) if isinstance(n, t.Var) and n.same_as(k) else None)
    assert found


def test_repeated_alias_after_memory_write_only_certifies_capture_identity():
    t, _ = fixture()
    a = t.decl_buffer((1,), "float32", name="a")
    v, first, second = [t.Var(name, "float32") for name in ("v", "first", "second")]
    tree = extract_structure(t.SeqStmt([
        t.Bind(v, t.BufferLoad(a, [0])),
        t.Bind(first, v),
        t.BufferStore(a, t.FloatImm("float32", 7), [0]),
        t.Bind(second, v)]))
    root = interpret(tree, lambda n, d: ())
    definitions = [n.binding_output.definition for n in nodes(root) if n.binding_output]
    assert len(definitions) == 3
    assert definitions[1].parents == definitions[2].parents == (definitions[0],)
    assert definitions[1].parents[0] is definitions[2].parents[0]
    # This is not a workload/version-consumption test. B2 must materialize the
    # shared value before claiming reuse across the intervening write.
