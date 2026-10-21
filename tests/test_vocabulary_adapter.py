"""Native operation consumers run on interpreted frames, not a second visitor."""
from dataclasses import replace

import pytest

from conftest import needs_tilelang
from test_access_facts import fixture
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.dependencies.evaluation_scope import scope_for
from tilesight_for_tilelang.semantics.dependencies.source_input import collect_source
from tilesight_for_tilelang.semantics.dependencies.recursive import interpret, root_domain
from tilesight_for_tilelang.semantics.structure import extract_structure
from tilesight_for_tilelang.semantics.vocabulary_adapter import VocabularyAdapter

pytestmark = needs_tilelang


def nodes(root):
    yield root
    for _, child in root.children:
        yield from nodes(child)


def collect(walker, statement, *, classify_loop=None):
    adapter = VocabularyAdapter(walker)
    result = collect_source(extract_structure(statement), walker.env, walker._events(),
                            adapter.leaf, scope=adapter.scope, binding=adapter.binding,
                            classify_loop=classify_loop or adapter.classify_loop)
    return adapter, result


def region(t, buffer, starts=None, extents=None):
    from tilelang import tvm
    return t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.region"),
                        t.BufferLoad(buffer, starts or [0] * len(buffer.shape)),
                        3, *(extents or list(buffer.shape)))


def launch(t, var, tag, extent, body):
    from tilelang import tvm
    iv = t.IterVar(tvm.ir.Range(0, extent), var, t.IterVar.ThreadIndex, tag)
    return t.AttrStmt(iv, "thread_extent", extent, body)


def forbid_old_visitor(walker):
    def forbidden(*args, **kwargs):
        pytest.fail("recursive vocabulary entered an obsolete structural visitor")
    for name in ("_stmt", "_if", "_for", "_parallel", "_flatten", "_store", "_bind_launch"):
        setattr(walker, name, forbidden)


def test_tile_copy_call_facts_and_loop_metadata_without_old_traversal():
    from tilelang import tvm
    t, w = fixture()
    k = t.Var("k", "int32")
    a = t.decl_buffer((32,), "float32", name="a")
    s = t.decl_buffer((8,), "float32", name="s", scope="shared")
    call = t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.copy"), region(t, a, [k * 8], [8]), region(t, s))
    loop = t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(call),
                 annotations={"tl_pipelined_num_stages": 2})
    forbid_old_visitor(w)
    old_env = w.env
    adapter, result = collect(w, loop)
    leaf = next(n for n in nodes(result.root) if n.products)
    product, = leaf.products
    event = result.event_for(leaf.source, product)
    assert product.kind == "load" and product.accesses[0].executed_elements == 8
    assert product.call_facts is event.call
    owner, = event.owning_loops
    assert owner.variable.same_as(k) and owner.extent == 4 and owner.execution == "temporal"
    assert owner.pipeline_schedule.annotations[0][0] == "tl_pipelined_num_stages"
    assert owner.source == result.root.source
    assert w.env is old_env and not w.loop_stack
    assert not adapter.gaps


def test_element_store_passes_real_lanes_and_counts_once():
    t, w = fixture()
    i = t.Var("i", "int32")
    a = t.decl_buffer((16,), "float32", name="a")
    b = t.decl_buffer((16,), "float32", name="b")
    forbid_old_visitor(w)
    _, result = collect(w, t.For(i, 0, 16, t.ForKind.PARALLEL,
        t.BufferStore(b, t.BufferLoad(a, [i]) + t.FloatImm("float32", 1), [i])))
    leaf = next(n for n in nodes(result.root) if n.products)
    assert [p.kind for p in leaf.products] == ["load", "elementwise", "store"]
    compute = leaf.products[1]
    assert w.bufs[compute.output].shape == (16,)
    assert dict((op, count) for op, count, _ in compute.ops)["add"] == 1
    assert leaf.products[0].accesses[0].executed_elements == 16
    assert leaf.products[-1].accesses[-1].executed_elements == 16
    event = result.event_for(leaf.source, compute)
    assert event.participation.logical_lanes == (("i", 16, "parallel"),)
    assert leaf.domain.axes[0].execution == "parallel_element"  # Not projected/consumed yet.


def test_branch_leaf_roles_declared_grid_and_frame_cleanup():
    from tilelang import tvm
    t, w = fixture()
    bx, tx = t.Var("bx", "int32"), t.Var("tx", "int32")
    shared = t.decl_buffer((8,), "float32", name="shared", scope="shared")
    fill = t.Evaluate(t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.fill"), region(t, shared), 0))
    body = launch(t, bx, "blockIdx.x", 4, launch(t, tx, "threadIdx.x", 64,
        t.SeqStmt([t.IfThenElse(bx != 2, t.IfThenElse(tx < 32, fill, None), fill), fill])))
    # Deliberately stale outer state must be overridden even when the new value is empty.
    w.path_predicates, w._access_guards, w.thread_select = ("old",), (("old", "old"),), (2, 2, 3)
    adapter, result = collect(w, body)
    leaves = [n for n in nodes(result.root) if n.products]
    assert len(leaves) == 4
    events = [result.event_for(n.source, n.products[0]) for n in leaves]
    assert all(event.participation.work_coordinates == (("bx", 4),) for event in events)
    assert [event.participation.physical_threads for event in events] == [(0, 32), (0, 32), (0, 64), (0, 64)]
    assert [s.value for s in leaves[2].order if s.kind == "choice"] == ["else"]
    assert len(events[0].participation.guard_facts) == 2
    assert not events[-1].participation.predicate_expressions
    assert w.path_predicates == ("old",) and w.thread_select == (2, 2, 3)
    assert w._access_guards == (("old", "old"),)
    assert adapter.launch_axes["blockIdx.x"].extent == 4
    assert adapter.launch_axes["threadIdx.x"].extent == 64


def test_scope_owned_effect_and_barrier_declaration_are_finalized_once():
    from tilelang import tvm
    t, w = fixture()
    barrier = t.Var("barriers", "handle")
    tx = t.Var("tx", "int32")
    collective = t.call_intrin("float32", tvm.ir.Op.get("tl.shfl_sync"),
        t.IntImm("uint32", 4294967295), t.FloatImm("float32", 1), 0, 32)
    block = t.SBlock([], [], [], "block",
                    t.SeqStmt([t.Bind(t.Var("value", "float32"), collective), t.Evaluate(1)]),
                    annotations={"barrier_init": {barrier: [128, 256]}})
    adapter, result = collect(w, launch(t, tx, "threadIdx.x", 256,
        t.SBlockRealize([], t.const(True, "bool"), block)))
    collector = w._events()
    assert len(collector.declarations) == 1
    assert collector.declarations[0].count_values == (128, 256)
    effect_events = [e for e in collector.events if e.effects]
    assert len(effect_events) == 1 and effect_events[0].kind == "binding"
    assert effect_events[0].effects[0].call == "tl.shfl_sync"
    assert collector.original_products[effect_events[0].event_id] == ()
    assert set(collector.original_products) == {e.event_id for e in collector.events}
    assert adapter.gaps and any(n.gaps for n in nodes(result.root))


def test_binding_and_scalar_updates_execute_once_in_live_collection(monkeypatch):
    t, w = fixture()
    scalar = t.decl_buffer((1,), "int32", name="counter", scope="local.var")
    v = t.Var("v", "int32")
    tree = extract_structure(t.SeqStmt([t.BufferStore(scalar, 2, [0]),
        t.Bind(v, t.BufferLoad(scalar, [0]) + 1), t.Evaluate(v)]))
    context_type = type(w.env)
    original_bind, original_store = context_type.bind_value, context_type.assign_scalar
    bound, stored = [], []
    def bind(self, variable, *args, **kwargs):
        result = original_bind(self, variable, *args, **kwargs)
        if variable.same_as(v):
            bound.append(self.definitions[variable])
        return result
    def store(self, buffer, *args, **kwargs):
        result = original_store(self, buffer, *args, **kwargs)
        if buffer.data.same_as(scalar.data):
            stored.append(self.definitions[buffer.data])
        return result
    monkeypatch.setattr(context_type, 'bind_value', bind)
    monkeypatch.setattr(context_type, 'assign_scalar', store)
    adapter = VocabularyAdapter(w)
    result = collect_source(tree, w.env, w._events(), adapter.leaf,
                            scope=adapter.scope, binding=adapter.binding)
    binding = next(n for n in nodes(result.root) if n.binding_output is not None)
    assert len(bound) == len(stored) == 1
    assert binding.binding_output.definition is bound[0]
    definition, = adapter.definitions
    assert definition.definition is binding.binding_output.definition
    assert definition.context.definitions[v] is definition.definition
    assert int(definition.context.analyzer.simplify(definition.definition.value)) == 3
    assert not result.products


@pytest.mark.parametrize("extent", [0, 3])
def test_introduced_axis_retains_extent_without_header_reinterpretation(extent):
    t, w = fixture()
    k = t.Var("k", "int32")
    root = interpret(extract_structure(t.For(k, 0, extent, t.ForKind.SERIAL, t.Evaluate(0))),
                     lambda n, d: (), domain=root_domain(w.env))
    assert root.introduced_axis.extent == extent
    assert root.domain.axes == ()
    if extent == 0:
        assert root.children[0][1].interpretation_status == "empty"


def test_selected_slot_scope_is_not_restored_as_a_temporal_axis():
    t, w = fixture()
    k, s = t.Var("k", "int32"), t.Var("s", "int32")
    adapter, result = collect(w, t.For(k, 0, 8, t.ForKind.SERIAL,
        t.For(s, 0, 3, t.ForKind.SERIAL, t.IfThenElse(t.EQ(s, k % 3), t.Evaluate(1), None))))
    leaf_event = next(e for e in w._events().events if e.kind == "evaluate")
    assert [owner.execution for owner in leaf_event.owning_loops] == ["temporal", "selected_slot"]
    selector = next(n for n in nodes(result.root) if n.kind == "selector")
    assert selector.introduced_axis.extent == 3
    assert not adapter.gaps


@pytest.mark.parametrize("same_scope", [True, False])
def test_actual_elementwise_consumer_uses_invocation_definition_scope(same_scope):
    from test_expression_domains import prefix
    t, w = fixture()
    i, v = t.Var("i", "int32"), t.Var("v", "float32")
    a = t.decl_buffer((64,), "float16", name="a")
    b = t.decl_buffer((256,), "float32", name="b", scope="local.fragment")
    root = interpret(extract_structure(t.For(i, 0, 256, t.ForKind.PARALLEL,
        t.BufferStore(b, v, [i]))), lambda n, d: (), domain=root_domain(w.env))
    leaf = root.children[0][1]
    context = leaf.domain.expression_context.fork()
    # An explicit producer fixture; float lexical interpretation is audited separately.
    definition_domain = leaf.domain if same_scope else replace(leaf.domain, predicates=(i < 256,))
    context.bind_value(v, prefix(t, i, a), evaluation_scope=scope_for(definition_domain))
    domain = replace(leaf.domain, expression_context=context)
    leaf = replace(leaf, domain=domain, measure=replace(leaf.measure, domain=domain))
    root = replace(root, children=(("body", leaf),))
    adapter = VocabularyAdapter(w)
    if not same_scope:
        with pytest.raises(Refusal, match="different execution scopes"):
            with adapter.scope(root, root.domain, ()):
                adapter.leaf(leaf, leaf.domain, (root,))
        assert not hasattr(w, "_invocation_evaluation_scope")
        return
    with adapter.scope(root, root.domain, ()):
        event_id = adapter.leaf(leaf, leaf.domain, (root,))
    products = w._events().original_products[event_id]
    assert products[0].accesses[0].executed_elements == 64
    assert products[-1].accesses[-1].executed_elements == 256
    assert not hasattr(w, "_invocation_evaluation_scope")


def test_failed_vocabulary_preserves_progress_and_does_not_emit_later_work(tmp_path):
    import json
    from tilesight_for_tilelang import api
    from tilesight_for_tilelang.report import write_bundle
    from tilesight_for_tilelang.progress import AnalysisProgress
    t, w = fixture()
    body = t.SeqStmt([t.Evaluate(t.call_extern("int32", "unknown")), t.Evaluate(1)])
    w.progress = AnalysisProgress()
    w.progress.enter("source_collection")
    tree = extract_structure(body)
    w.progress.source_tree(tree)
    adapter = VocabularyAdapter(w)
    with pytest.raises(Refusal) as failure:
        collect_source(tree, w.env, w._events(), adapter.leaf, scope=adapter.scope, binding=adapter.binding)
    assert len([e for e in w._events().events if e.kind == "evaluate"]) == 1
    assert w.progress.payload()["interruption"]  # Precise interruption, no fabricated completion.
    w.progress.collect(w)
    profile = api.Profile("partial", {"file": "fixture.py", "function": "build", "target_arch": "sm_90a"},
                          refusal=failure.value.payload(), progress=w.progress)
    paths = write_bundle(profile, tmp_path)
    payload = json.loads(paths["json"].read_text())
    assert "estimate" not in payload and "source_collection" in paths["table:analysis_gaps"].read_text()
    assert "CALL_EFFECT_UNSUPPORTED" in paths["html"].read_text()
    trace = json.loads(paths["perfetto"].read_text())
    assert trace["diagnostic_only"] is True
    assert all("dur" not in event for event in trace["traceEvents"])
    assert trace["adapter_analysis_progress"] == payload["analysis_progress"]


def test_real_gemm_clear_uses_temporal_loop_not_selected_slot():
    from tilelang import tvm
    t, w = fixture()
    k, slot = t.Var("k", "int32"), t.Var("slot", "int32")
    a = t.decl_buffer((16, 16), "float16", name="a", scope="shared")
    b = t.decl_buffer((16, 16), "float16", name="b", scope="shared")
    c = t.decl_buffer((16, 16), "float32", name="c", scope="local.fragment")
    args = [region(t, buf) for buf in (a, b, c)] + [
        False, False, 16, 16, 16, 0, k == 0, 16, 16, 0, 0, 1, 0, 0, 0, 0]
    call = t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.gemm"), *args)
    forbid_old_visitor(w)
    _, result = collect(w, t.For(k, 0, 3, t.ForKind.SERIAL,
        t.For(slot, 0, 2, t.ForKind.SERIAL,
            t.IfThenElse(t.EQ(slot, k % 2), t.Evaluate(call), None))))
    leaf = next(n for n in nodes(result.root) if n.products)
    gemm, = leaf.products
    assert gemm.initialization.loop == result.root.source
    event = result.event_for(leaf.source, gemm)
    assert event.participation.temporal == (result.root.source.node_id,)
    assert [owner.execution for owner in event.owning_loops] == ["temporal", "selected_slot"]


@pytest.mark.parametrize("axis_kind", ["thread", "element"])
def test_residual_participation_predicate_is_not_priced_as_full_box(axis_kind):
    from tilesight_for_tilelang.progress import AnalysisProgress
    from tilelang import tvm
    t, w = fixture()
    coordinate = t.Var("coordinate", "int32")
    buffer = t.decl_buffer((64,), "float32", name="target", scope="local.fragment")
    if axis_kind == "thread":
        work = t.Evaluate(t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.fill"), region(t, buffer), 0))
        body = launch(t, coordinate, "threadIdx.x", 64,
                      t.IfThenElse(t.EQ(coordinate % 2, 0), work, None))
    else:
        work = t.BufferStore(buffer, t.FloatImm("float32", 1), [coordinate])
        body = t.For(coordinate, 0, 64, t.ForKind.PARALLEL,
                     t.IfThenElse(t.EQ(coordinate % 2, 0), work, None))
    tree = extract_structure(body)
    w.progress = AnalysisProgress()
    w.progress.source_tree(tree)
    adapter = VocabularyAdapter(w)
    with pytest.raises(Refusal, match="residual activation"):
        collect_source(tree, w.env, w._events(), adapter.leaf, scope=adapter.scope, binding=adapter.binding)
    assert all(not products for products in w._events().original_products.values())
    assert adapter.gaps
    expected_source = next(n.source for n in nodes(
        interpret(tree, lambda n, d: (), domain=root_domain(w.env))) if n.kind in ("store", "evaluate"))
    assert w.progress.interruption["source"] == expected_source.node_id


def test_block_predicate_definition_is_registered_once_without_binding_again():
    t, w = fixture()
    v = t.Var("predicate_value", "int32")
    block = t.SBlock([], [], [], "block", t.Evaluate(1))
    predicate = t.EQ(v, 2)
    body = t.SeqStmt([t.Bind(v, t.Add(1, 1)),
        t.SBlockRealize([], predicate, block)])
    checked = []
    original = w._check_expr
    def check(expression, actor, **kwargs):
        if expression is predicate or hasattr(expression, "same_as") and expression.same_as(predicate):
            checked.append(kwargs.get("source"))
        return original(expression, actor, **kwargs)
    w._check_expr = check
    adapter, result = collect(w, body)
    owner = next(n for n in nodes(result.root) if n.kind == "block_realize")
    assert checked == [owner.source]
    definition, = adapter.definitions
    record = w._definition_consumers().records[id(definition.definition)]
    assert record.external and record.element_consumers == 0


@pytest.mark.parametrize("role", [False, True])
def test_full_cta_is_not_implicitly_a_ws_role_for_named_barrier(role):
    from tilelang import tvm
    t, w = fixture()
    tx = t.Var("tx", "int32")
    arrival = t.Evaluate(t.call_intrin("handle", tvm.ir.Op.get("tl.named_barrier_arrive"), 1, 32))
    body = launch(t, tx, "threadIdx.x", 64,
                  t.IfThenElse(tx < 32, arrival, None) if role else arrival)
    _, result = collect(w, body)
    events = [event for event in w._events().events if event.kind == "evaluate"]
    assert len(events) == 1 and len(events[0].effects) == 1
    assert len(result.products) == (1 if role else 0)
