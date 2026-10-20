"""Classification does not grant tile reordering or replace recursive state."""
import pytest

from conftest import needs_tilelang, example_request
from test_access_facts import fixture
from test_vocabulary_adapter import collect, nodes, forbid_old_visitor
from tilesight_for_tilelang.semantics.element_loops import ElementLoopClassifier
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain

pytestmark = needs_tilelang


@pytest.mark.parametrize("kind", ["serial", "unrolled", "vectorized"])
@pytest.mark.parametrize("begin,count", [(0, 8), (3, 8), (3, 1)])
def test_single_store_element_counting_keeps_original_axis(kind, begin, count):
    t, w = fixture()
    i = t.Var("i", "int32")
    a, b = [t.decl_buffer((count,), "float32", name=name) for name in ("a", "b")]
    store = t.BufferStore(b, t.BufferLoad(a, [i - begin]) + 1, [i - begin])
    loop = t.For(i, begin, count, getattr(t.ForKind, kind.upper()), store)
    forbid_old_visitor(w)
    _, source = collect(w, loop)
    axis = source.root.introduced_axis
    assert axis.execution == "serial_element" and axis.variable.same_as(i)
    leaf = next(n for n in nodes(source.root) if n.products)
    assert leaf.products[0].accesses[0].executed_elements == count
    assert leaf.products[-1].accesses[-1].executed_elements == count


@pytest.mark.parametrize("case", [
    "scan", "alias_scan", "alias_view", "accumulation", "control", "pipeline",
    "branch", "effect", "known_content",
    "cancelled_axis", "modulo_one_axis", "pointer_alias",
])
def test_non_element_serial_bodies_remain_recursively_temporal(case):
    from tilelang import tvm
    t, w = fixture()
    i = t.Var("i", "int32")
    b = t.decl_buffer((16,), "float32", name="b")
    read_buffer, index, target_index = b, i, i
    if case in ("alias_scan", "alias_view"):
        read_buffer = t.decl_buffer((16,), "float32", name="view", data=b.data,
                                   elem_offset=1 if case == "alias_view" else 0)
    if case in ("scan", "alias_scan"):
        index = i - 1
    if case == "accumulation":
        index = target_index = 0
    elif case == "known_content":
        w.env.contents[b.data] = ((16,), ("fill", 0.0))
        index = 0
    elif case in ("cancelled_axis", "modulo_one_axis"):
        index = target_index = i - i if case == "cancelled_axis" else i % 1
    elif case == "pointer_alias":
        pointer = t.Var("pointer", b.data.type_annotation)
        w.env.vmap[pointer] = b.data
        read_buffer = t.decl_buffer((16,), "float32", name="view", data=pointer)
        index = i - 1
    body = t.BufferStore(b, t.BufferLoad(read_buffer, [index]) + 1, [target_index])
    if case == "control":
        scalar = t.decl_buffer((1,), "int32", name="state", scope="local.var")
        body = t.BufferStore(scalar, i, [0])
    elif case == "branch":
        body = t.IfThenElse(i > 3, body, None)
    elif case == "effect":
        body = t.Evaluate(t.call_intrin("handle", tvm.ir.Op.get("tirx.ptx_commit_group")))
    annotations = {"tl_pipelined_num_stages": 2} if case == "pipeline" else {}
    loop = extract_structure(t.For(i, 1, 8, t.ForKind.SERIAL, body, annotations=annotations))
    classify = ElementLoopClassifier(w._control_store)
    assert classify(loop, root_domain(w.env)) == "temporal"
    parsed = interpret(loop, lambda n, d: (), domain=root_domain(w.env), classify_loop=classify)
    assert parsed.introduced_axis.execution == "temporal"
    assert parsed.children


@pytest.mark.parametrize('family', ['binding', 'multiple', 'capture', 'cross_statement', 'view', 'address_alias', 'effect'])
def test_structured_serial_candidate_uses_all_original_reads_and_destinations(family):
    from tilelang import tvm
    t, w = fixture()
    i, v, q = t.Var('i', 'int32'), t.Var('v', 'float32'), t.Var('q', 'int32')
    a, b = [t.decl_buffer((16,), 'float32', name=n) for n in ('a', 'b')]
    raw = t.BufferLoad(a, [i]) * 2
    target = a if family in ('cross_statement', 'view') else b
    if family == 'cross_statement':
        raw = t.BufferLoad(a, [i - 1])
    elif family == 'view':
        view = t.decl_buffer((16,), 'float32', data=a.data, name='view', elem_offset=1)
        raw = t.BufferLoad(view, [i])
    elif family == 'effect':
        raw = t.call_extern('float32', 'unknown')
    statements = [t.Bind(v, raw), t.BufferStore(target, v + 1, [i])]
    if family == 'multiple':
        statements.append(t.BufferStore(b, t.BufferLoad(b, [i]) + 1, [i]))
    elif family == 'address_alias':
        statements = [t.Bind(q, i), t.BufferStore(b, raw, [q])]
    tree = extract_structure(t.For(i, 1, 8, t.ForKind.SERIAL, t.SeqStmt(statements)))
    classifier = ElementLoopClassifier(w._control_store)
    before = (dict(w.env.vmap), dict(w.env.definitions))
    expected = 'temporal' if family in ('cross_statement', 'view', 'address_alias', 'effect') else 'serial_element'
    assert classifier(tree, root_domain(w.env)) == expected
    assert before == (w.env.vmap, w.env.definitions)


@pytest.mark.parametrize("effect", [False, True])
def test_explicit_parallel_is_not_downgraded(effect):
    from tilelang import tvm
    t, w = fixture()
    i = t.Var("i", "int32")
    b = t.decl_buffer((8,), "float32", name="b")
    store = t.BufferStore(b, t.FloatImm("float32", 1), [i])
    body = t.SeqStmt([store, t.Evaluate(t.call_intrin(
        "handle", tvm.ir.Op.get("tirx.ptx_commit_group"))) if effect else store])
    loop = extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, body))
    parsed = interpret(loop, lambda n, d: (),
                       classify_loop=ElementLoopClassifier(w._control_store))
    assert parsed.introduced_axis.execution == "parallel_element"
    assert len(parsed.children[0][1].children) == 2


def test_compatible_alias_point_update_is_not_mistaken_for_scan():
    t, w = fixture()
    i = t.Var("i", "int32")
    b = t.decl_buffer((8,), "float32", name="b")
    view = t.decl_buffer((8,), "float32", name="view", data=b.data)
    tree = extract_structure(t.For(i, 0, 8, t.ForKind.SERIAL,
        t.BufferStore(b, t.BufferLoad(view, [i]) + 1, [i])))
    domain = root_domain(w.env)
    before = (dict(domain.expression_context.vmap), dict(domain.expression_context.definitions))
    classify = ElementLoopClassifier(w._control_store)
    assert classify(tree, domain) == classify(tree, domain) == "serial_element"
    assert before == (domain.expression_context.vmap, domain.expression_context.definitions)


def test_classifier_receives_isolated_incoming_context():
    t, w = fixture()
    i, flag = t.Var("i", "int32"), t.Var("flag", "int32")
    w.env.bind_value(flag, t.IntImm("int32", 2))
    seen = []
    def classifier(node, domain):
        seen.append(int(domain.expression_context.subst(flag)))
        domain.expression_context.vmap[flag] = t.IntImm("int32", 99)
        return "temporal"
    tree = interpret(extract_structure(t.For(i, 0, 2, t.ForKind.SERIAL, t.Evaluate(flag))),
                     lambda n, d: (), domain=root_domain(w.env), classify_loop=classifier)
    assert seen and set(seen) == {2}
    leaf = next(n for n in nodes(tree) if n.kind == "evaluate")
    assert int(leaf.domain.expression_context.subst(flag)) == 2


def test_real_sum_intake_never_calls_old_structural_collector():
    from tilesight_for_tilelang.entry import resolve
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.analyze import _Walker
    request = example_request("sum")
    source = resolve(request)
    captured = capture(source.prim_func, target_arch=request.target_arch,
                       pass_configs=dict(source.pass_configs))
    walker = _Walker(captured.planned, captured, request.bindings)
    forbid_old_visitor(walker)
    _, result = collect(walker, walker.structure.statement)
    axes = [n.introduced_axis for n in nodes(result.root)
            if n.introduced_axis is not None and not n.introduced_axis.physical_tag]
    assert [(axis.execution, axis.extent) for axis in axes] == [
        ("serial_element", 2), ("parallel_element", 8192), ("parallel_element", 2)]
    assert len(result.products) == 5
    assert len(walker._events().events) == 17
    products = list(result.originals.values())
    assert [p.kind for p in products] == [
        "load", "elementwise", "reduce", "elementwise", "store"]
    assert [a.executed_elements for a in products[1].accesses] == [16384, 16384]
    assert [a.executed_elements for a in products[3].accesses] == [2, 2]
