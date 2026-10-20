"""Reachable effects are checked separately from arithmetic workload."""

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.context import ExpressionContext
from tilesight_for_tilelang.semantics.contracts import Buf, SourceRef
from tilesight_for_tilelang.semantics.operations import boolean_flag, gemm_clear, validate_expression
from tilesight_for_tilelang.semantics.structure import extract_structure

pytestmark = needs_tilelang


def fixture():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Walker
    t = tvm.tirx
    walker = _Walker.__new__(_Walker)
    walker.tirx, walker.env = t, ExpressionContext({})
    walker.thread_var, walker.thread_extent, walker.thread_select = None, 32, None
    walker.loop_stack, walker.loop_vars, walker.loop_extents = [], {}, {}
    walker.data_vars, walker.counter, walker.bufs, walker.notes = set(), 0, {}, []
    return t, walker


@pytest.mark.parametrize("position", ["evaluate", "pure_argument", "sync_argument", "binding", "index",
                                     "store_value", "condition", "extent", "start"])
def test_unknown_effect_cannot_hide_in_expression_positions(position):
    t, walker = fixture()
    bad = t.call_extern("int32", "mutate")
    x, i = t.decl_buffer((8,), "int32", scope="local"), t.Var("i", "int32")
    pure = t.Cast("float32", bad)
    statements = {
        "evaluate": t.Evaluate(bad),
        "pure_argument": t.Evaluate(t.call_intrin("float32", "tirx.sqrt", pure)),
        "sync_argument": t.Evaluate(t.call_intrin("handle", "tirx.ptx_wait_group", bad)),
        "binding": t.Bind(i, bad),
        "index": t.BufferStore(x, t.IntImm("int32", 1), [bad]),
        "store_value": t.BufferStore(x, bad, [0]),
        "condition": t.IfThenElse(bad > 0, t.Evaluate(0), None),
        "extent": t.For(i, 0, bad, t.ForKind.SERIAL, t.Evaluate(0)),
        "start": t.For(i, bad, 0, t.ForKind.SERIAL, t.Evaluate(0)),
    }
    with pytest.raises(Refusal, match="CALL_EFFECT_UNSUPPORTED"):
        walker._stmt(extract_structure(statements[position]), None, [])


def test_only_dead_statement_bodies_and_conditional_expression_arms_are_pruned():
    t, walker = fixture()
    bad = t.call_extern("int32", "mutate")
    i = t.Var("i", "int32")
    for statement in (t.IfThenElse(t.const(False, "bool"), t.Evaluate(bad), None),
                      t.For(i, 0, 0, t.ForKind.SERIAL, t.Evaluate(bad))):
        walker._stmt(extract_structure(statement), None, [])
    conditional = t.call_intrin("int32", "tirx.if_then_else", t.const(True, "bool"), 1, bad)
    assert validate_expression(conditional, walker.env) == ()
    with pytest.raises(Refusal, match="CALL_EFFECT_UNSUPPORTED"):
        validate_expression(t.Select(t.const(True, "bool"), t.IntImm("int32", 1), bad), walker.env)


def test_parallel_evaluate_is_checked_and_known_effect_is_retained():
    t, walker = fixture()
    with pytest.raises(Refusal, match="CALL_EFFECT_UNSUPPORTED"):
        walker._flatten(extract_structure(t.Evaluate(t.call_extern("int32", "mutate"))), None, [], [])
    source = SourceRef(("root",))
    call = t.call_intrin("handle", "tirx.ptx_wait_group", 0)
    walker._flatten(extract_structure(t.Evaluate(call)), None, [], [])
    record, = walker.effects
    assert record.source == source and record.call == "tirx.ptx_wait_group"
    assert record.category == "async_group" and record.treatment == "recorded_unproven"


def test_binding_values_are_checked_before_simplification_erases_effect():
    t, walker = fixture()
    bad = t.call_extern("int32", "mutate")
    with pytest.raises(Refusal, match="CALL_EFFECT_UNSUPPORTED"):
        walker._stmt(extract_structure(t.Bind(t.Var("x", "int32"), t.Mul(bad, t.IntImm("int32", 0)))), None, [])


def test_spatial_block_binding_is_lexical_and_false_body_is_not_visited():
    from tilelang import tvm
    t, walker = fixture()
    axis = t.Var("v", "int32")
    iv = t.IterVar(tvm.ir.Range(0, 8), axis, 0)
    seen = []
    walker._evaluate = lambda value, actor, out: seen.append(walker.env.const(value, "bound axis"))
    block = t.SBlock([iv], [], [], "spatial", t.Evaluate(axis))
    walker._stmt(extract_structure(t.SBlockRealize([3], True, block)), None, [])
    assert seen == [3] and axis not in walker.env.vmap
    dead = t.SBlock([], [], [], "dead", t.Evaluate(t.call_extern("int32", "mutate")))
    walker._stmt(extract_structure(t.SBlockRealize([], False, dead)), None, [])


@pytest.mark.parametrize("boundary", ["predicate", "init", "axis", "alias"])
def test_unsupported_block_semantics_are_not_discarded(boundary):
    from tilelang import tvm
    t, walker = fixture()
    x = t.decl_buffer((8,), "int32")
    y = t.decl_buffer((8,), "int32")
    axis = t.IterVar(tvm.ir.Range(0, 8), t.Var("r", "int32"), 2)
    kwargs = {"init": t.Evaluate(0)} if boundary == "init" else {}
    if boundary == "alias":
        kwargs["match_buffers"] = [t.MatchBufferRegion(y, t.BufferRegion(x, [tvm.ir.Range(0, 8)]))]
    block = t.SBlock([axis] if boundary == "axis" else [], [], [], "block", t.Evaluate(0), **kwargs)
    root = t.SBlockRealize([0] if boundary == "axis" else [],
                           t.Var("p", "bool") if boundary == "predicate" else True, block)
    with pytest.raises(Refusal, match="BLOCK_.*UNSUPPORTED"):
        walker._stmt(extract_structure(root), None, [])


def test_boolean_flags_do_not_treat_unknown_conditions_as_accumulation():
    t, walker = fixture()
    assert boolean_flag(t.const(True, "bool"), walker.env, "clear") is True
    for value in (t.Var("clear", "bool"), t.IntImm("int32", 2)):
        with pytest.raises(Refusal, match="OPERATION_FLAG_UNRESOLVED"):
            boolean_flag(value, walker.env, "clear")


@pytest.mark.parametrize("start", [0, 5])
def test_gemm_first_write_is_proved_in_owning_temporal_loop(start):
    from tilelang import tvm
    t, walker = fixture()
    k = t.Var("k", "int32")
    tree = extract_structure(t.For(k, start, 4, t.ForKind.SERIAL, t.Evaluate(0)))
    walker.env.bind_range(k, tvm.ir.Range.from_min_extent(start, 4))
    accumulates, initialization = gemm_clear(k == start, walker.env, (tree, start))
    assert accumulates and initialization.loop == tree.source
    assert initialization.rule == "first_iteration_overwrite_then_accumulate"
    if start:
        assert gemm_clear(k == 0, walker.env, (tree, start)) == (True, None)


@pytest.mark.parametrize("form", ["outer", "same_name", "periodic", "parallel", "unknown"])
def test_gemm_first_write_rejects_unproved_owner_or_predicate(form):
    t, walker = fixture()
    k, other = t.Var("k", "int32"), t.Var("k", "int32")
    tree = extract_structure(t.For(k, 0, 4, t.ForKind.PARALLEL if form == "parallel" else t.ForKind.SERIAL, t.Evaluate(0)))
    condition = other == 0 if form in ("outer", "same_name") else (k % 2 == 0 if form == "periodic" else k == 0)
    if form == "unknown":
        condition = t.Var("clear", "bool")
    with pytest.raises(Refusal, match="OPERATION_FLAG_UNRESOLVED"):
        gemm_clear(condition, walker.env, (tree, 0))


def test_one_iteration_clear_is_constant_and_each_operation_retains_fact():
    from tilelang import tvm
    t, walker = fixture()
    k = t.Var("k", "int32")
    tree = extract_structure(t.For(k, 0, 4, t.ForKind.SERIAL, t.Evaluate(0)))
    first, second = (gemm_clear(k == 0, walker.env, (tree, 0))[1] for _ in range(2))
    assert first is not second and first == second
    walker.env.bind_value(k, t.IntImm("int32", 0))
    assert gemm_clear(k == 0, walker.env, (tree, 0)) == (False, None)


def test_effect_retains_thread_predicate_and_logical_domain():
    t, walker = fixture()
    i = t.Var("i", "int32")
    wait = t.Evaluate(t.call_intrin("handle", "tirx.ptx_wait_group", 0))
    body = t.For(i, 0, 4, t.ForKind.PARALLEL, t.IfThenElse(i < 2, wait, None))
    walker._flatten(extract_structure(body), None, [], [], (32, 64))
    record, = walker.effects
    assert record.threads == (32, 64) and record.logical_lanes == (("i", 4, "parallel"),)
    assert record.predicate == "i < 2" and record.source.node_id.endswith("body/then")


def test_conditional_expression_effect_retains_arm_predicate_but_select_is_eager():
    t, walker = fixture()
    p = t.Var("p", "bool")
    shuffle = t.call_intrin("int32", "tirx.tvm_warp_shuffle", -1, 7, 0, 32, 32)
    value = t.call_intrin("int32", "tirx.if_then_else", p, shuffle, shuffle)
    yes, no = validate_expression(value, walker.env, predicate="outer")
    assert yes.predicate == "(outer) && (p)"
    assert "not" in no.predicate.lower() or "!" in no.predicate or "~" in no.predicate
    records = validate_expression(t.Select(p, shuffle, shuffle), walker.env, predicate="outer")
    assert all(record.predicate == "outer" for record in records)


def test_effect_arguments_capture_lexical_values_and_loop_identity():
    t, walker = fixture()
    argument = t.Var("group", "int32")
    call = t.call_intrin("handle", "tirx.ptx_wait_group", argument)
    owners = (SourceRef(("root", "body")),)
    walker.env.bind_value(argument, t.IntImm("int32", 2))
    first, = validate_expression(call, walker.env, loop_sources=owners, statement_call=True)
    walker.env.bind_value(argument, t.IntImm("int32", 3))
    second, = validate_expression(call, walker.env, loop_sources=owners, statement_call=True)
    assert first.arguments == second.arguments == ("group",)
    assert first.resolved_arguments == ("2",) and second.resolved_arguments == ("3",)
    assert int(first.operands[0]) == 2 and first.loop_sources == owners


def test_effectful_slot_probe_neither_collapses_nor_records_outside_loop():
    t, walker = fixture()
    i = t.Var("slot", "int32")
    shuffle = t.call_intrin("int32", "tirx.tvm_warp_shuffle", -1, 7, 0, 32, 32)
    guard = t.EQ(i, t.Mul(shuffle, t.IntImm("int32", 0)))
    tree = extract_structure(t.For(i, 0, 2, t.ForKind.SERIAL, t.IfThenElse(guard, t.Evaluate(0), None)))
    assert not walker._slot_select(tree, None, [], 0, 2)
    assert not getattr(walker, "effects", ())
    walker.loop_stack, walker.loop_vars, walker.loop_sites = [i], {i: "slot"}, [(tree, 0)]
    walker._check_expr(guard, None, source=tree.child("body").source)
    record, = walker.effects
    assert record.loops == ("slot",) and record.loop_sources == (tree.source,)


def test_parallel_loop_bound_effect_is_recorded_once():
    t, walker = fixture()
    i = t.Var("i", "int32")
    shuffle = t.call_intrin("int32", "tirx.tvm_warp_shuffle", -1, 7, 0, 32, 32)
    extent = t.Add(t.Mul(shuffle, t.IntImm("int32", 0)), t.IntImm("int32", 4))
    tree = extract_structure(t.For(i, 0, extent, t.ForKind.PARALLEL, t.Evaluate(0)))
    walker._stmt(tree, None, [])
    record, = walker.effects
    assert record.source == tree.source and record.loops == ()


@pytest.mark.parametrize("name,args", [
    ("tirx.ptx_wait_group", ()), ("tl.named_barrier_arrive", ()),
    ("tirx.ptx_commit_group", (1,)), ("tl.set_max_nreg", (32,)),
    ("tirx.tvm_warp_shuffle", (1, 2, 3, 4)),
])
def test_effect_call_arity_is_not_guessed(name, args):
    from tilelang import tvm
    t, walker = fixture()
    call = t.call_intrin("int32", tvm.ir.Op.get(name), *args)
    with pytest.raises(Refusal, match="CALL_ARGUMENTS_UNSUPPORTED"):
        validate_expression(call, walker.env, statement_call=True)


def test_effect_control_arguments_and_dynamic_barrier_ids_have_structured_errors():
    from tilelang import tvm
    t, walker = fixture()
    bad = t.call_intrin("handle", "tirx.ptx_wait_group", t.FloatImm("float32", 1))
    with pytest.raises(Refusal, match="CALL_ARGUMENTS_UNSUPPORTED"):
        validate_expression(bad, walker.env, statement_call=True)
    identifier = t.Var("id", "int32")
    call = t.call_intrin("handle", tvm.ir.Op.get("tl.named_barrier_arrive"), identifier, 32)
    with pytest.raises(Refusal, match="UNBOUND_SYMBOL"):
        walker._stmt(extract_structure(t.Evaluate(call)), (0, 32), [])
    walker.env.bind_value(identifier, t.IntImm("int32", 2))
    result = []
    walker._stmt(extract_structure(t.Evaluate(call)), (0, 32), result)
    assert result[0][1].barrier == ("arrive", 2)


def test_copy_annotation_calls_are_checked_and_definition_time_facts_retained():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.operations import call_facts
    t, walker = fixture()
    a, b = t.decl_buffer((8,), "float32"), t.decl_buffer((8,), "float32", scope="shared")
    args = [t.BufferLoad(a, [0]), t.BufferLoad(b, [0])]
    unknown = t.Call("handle", tvm.ir.Op.get("tl.tileop.copy"), args,
                     annotations={"dst_block": t.call_extern("int32", "mutate")})
    with pytest.raises(Refusal, match="CALL_EFFECT_UNSUPPORTED"):
        validate_expression(unknown, walker.env, statement_call=True)
    target = t.Var("target", "int32")
    walker.env.bind_value(target, t.IntImm("int32", 1))
    call = t.Call("handle", tvm.ir.Op.get("tl.tileop.copy"), args, annotations={"dst_block": target})
    facts = call_facts(call, walker.env)
    assert int(dict(facts.annotations)["dst_block"]) == 1
    assert facts.operands[0].buffer.data.same_as(a.data)


def test_two_actual_gemm_calls_keep_independent_first_write_facts():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Region
    t, walker = fixture()
    k = t.Var("k", "int32")
    buffers = [t.decl_buffer((16, 16), "float32", name=n, scope="local") for n in ("a", "b", "c")]
    walker._region = lambda arg: _Region(arg.buffer, (0, 0), (16, 16))
    walker._on_chip = lambda region, *args, **kwargs: (Buf(region.buffer.name, "register", (16, 16), "fp32"), None)
    args = [t.BufferLoad(b, [0, 0]) for b in buffers] + [False, False, 16, 16, 16, 0, k == 0,
                                                       16, 16, 0, 0, 1, 0, 0, 0, 0]
    call = t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.gemm"), *args)
    tree = extract_structure(t.For(k, 0, 3, t.ForKind.SERIAL, t.SeqStmt([t.Evaluate(call), t.Evaluate(call)])))
    result = []
    walker._stmt(tree, None, result)
    first, second = result[0][1].body
    assert first.initialization.loop == second.initialization.loop == tree.source
    assert first.sources != second.sources
    assert first.call_facts.name == second.call_facts.name == "tl.tileop.gemm"
    read_c = next(access for access in first.accesses if access.value == "c" and access.mode == "read")
    assert read_c.initialization_excluded == first.initialization
    assert read_c.predicate == "not (%s)" % first.initialization.predicate
    assert len(first.call_facts.operands) == 19
    assert len(walker.call_sites) == 2
    assert walker.call_sites[0][0] != walker.call_sites[1][0]


def test_call_address_capture_preserves_storage_with_declared_contents():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.operations import call_facts
    t, walker = fixture()
    a, b = t.decl_buffer((8,), "float32"), t.decl_buffer((8,), "float32", scope="shared")
    walker.env.contents[a.data] = ((8,), ("fill", 7))
    i = t.Var("i", "int32")
    walker.env.bind_value(i, t.IntImm("int32", 2))
    region = t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.region"), t.BufferLoad(a, [i]), 1, 4)
    call = t.Call("handle", tvm.ir.Op.get("tl.tileop.copy"), [region, t.BufferLoad(b, [0])])
    facts = call_facts(call, walker.env)
    source = facts.operands[0].args[0]
    assert isinstance(source, t.BufferLoad) and source.buffer.data.same_as(a.data)
    assert int(source.indices[0]) == 2


def test_prescan_does_not_interpret_dead_or_malformed_region_calls():
    from tilelang import tvm
    from types import SimpleNamespace
    t, walker = fixture()
    malformed = t.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [])
    dead = t.IfThenElse(t.const(False, "bool"), t.Evaluate(malformed), None)
    assert walker._prescan(SimpleNamespace(body=dead)) == {}
    walker._stmt(extract_structure(dead), None, [])
    with pytest.raises(Refusal, match="CALL_ARGUMENTS_UNSUPPORTED"):
        walker._stmt(extract_structure(t.Evaluate(malformed)), None, [])


def test_handle_binding_cannot_replace_address_with_bound_tensor_contents():
    t, walker = fixture()
    a = t.decl_buffer((8,), "float32")
    walker.env.contents[a.data] = ((8,), ("fill", 7))
    ptr = t.Var("ptr", "handle")
    definition = t.Bind(ptr, t.call_intrin("handle", "tirx.address_of", t.BufferLoad(a, [0])))
    with pytest.raises(Refusal, match="ADDRESS_BINDING_UNSUPPORTED"):
        walker._stmt(extract_structure(definition), None, [])
    assert ptr not in walker.env.vmap


@pytest.mark.parametrize("kind,reducer", [("abssum", "sum"), ("absmax", "max")])
def test_absolute_reducers_include_abs_and_the_correct_combiner(kind, reducer):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.analyze import _Region
    t, walker = fixture()
    a, b = t.decl_buffer((8,), "float32", name="a", scope="local"), t.decl_buffer((1,), "float32", name="b", scope="local")
    walker._region = lambda arg: _Region(arg.buffer, (0,), tuple(int(e) for e in arg.buffer.shape))
    walker._on_chip = lambda region, *args, **kwargs: (Buf(region.buffer.name, "register", region.extents, "fp32"), None)
    walker._logical_axis = lambda region, dim: dim
    call = t.call_intrin("handle", tvm.ir.Op.get("tl.tileop.reduce"), t.BufferLoad(a, [0]), t.BufferLoad(b, [0]), kind, 0, True)
    output = []
    walker._stmt(extract_structure(t.Evaluate(call)), None, output)
    absolute, reduced = [op for _, op in output]
    assert absolute.ops == (("abs", 1.0, "cuda"),)
    assert reduced.inputs == (absolute.output,) and reduced.reducer == reducer
    assert not reduced.accumulate and reduced.sources == absolute.sources == (SourceRef(("root",)),)
