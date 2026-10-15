"""Whole-function admission evidence, independent of materialization/emission."""

from dataclasses import replace

import pytest

from conftest import needs_tilelang
from tilesight_for_tilelang.errors import Refusal

pytestmark = needs_tilelang


def fixture(*, family="basic", write="none", external=None, recurrence=False, alias=False,
            parent_loop=False, partial=False, opaque=False, load_predicate=False, conditional_allocation=False):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.context import ExpressionContext
    from tilesight_for_tilelang.semantics.contracts import ElementDefinition, ElementStatement, ParticipationDomain
    from tilesight_for_tilelang.semantics.definitions import DefinitionInventory
    from tilesight_for_tilelang.semantics.structure import extract_structure
    t, n = tvm.tirx, 8
    i, tx = t.Var("i", "int32"), t.Var("tx", "int32")
    a, y = t.decl_buffer((n,), "float32", name="a"), t.decl_buffer((n,), "float32", name="y")
    s = t.decl_buffer((n,), "float32", name="s", scope="shared")
    z = t.decl_buffer((n,), "float32", name="z", scope="shared", data=s.data if alias else None)
    v, left, right = (t.Var(name, "float32") for name in ("v", "left", "right"))
    binds = [t.Bind(v, t.BufferLoad(a, [i], predicate=i < 4 if load_predicate else None) * 2)]
    control = None
    lhs, rhs = v + 1, v - 1
    if family == "aliases":
        binds += [t.Bind(left, v), t.Bind(right, left)]
        lhs, rhs = left + 1, right - 1
    elif family == "diamond":
        binds += [t.Bind(left, v + 3), t.Bind(right, v - 5)]
        lhs, rhs = left * 7, right * 11
    elif family == "same_name":
        other = t.Var("v", "float32")
        binds += [t.Bind(other, t.BufferLoad(a, [i]) * 2)]
        lhs, rhs = v + other, v - other
    elif family == "duplicate":
        binds += [t.Bind(v, t.BufferLoad(a, [i]) * 3)]
    elif family == "private_parent":
        control = t.decl_buffer((1,), "int32", name="control", scope="local.var")
        binds += [t.Bind(right, t.Cast("float32", t.BufferLoad(control, [0])))]
        lhs = v + right
    if recurrence:
        lhs += t.BufferLoad(s, [(i + n - 1) % n])
    statements = [*binds]
    if write == "within":
        statements += [t.BufferStore(y, t.FloatImm("float32", 0), [i])]
    statements += [t.BufferStore(s, lhs, [i // 2 if partial else i]), t.BufferStore(z, rhs, [i])]
    if external == "evaluate":
        statements.append(t.Evaluate(v))
    elif external == "condition":
        statements.append(t.IfThenElse(v > 0, t.Evaluate(0), None))
    elif external == "address":
        statements.append(t.BufferStore(z, t.FloatImm("float32", 0), [t.Cast("int32", v)]))
    elif external == "attribute":
        statements.append(t.AttrStmt(i, "annotation", v, t.Evaluate(0)))
    group_stmt = t.For(i, 0, n, t.ForKind.PARALLEL, t.SeqStmt(statements))
    before, after = [], []
    if write in ("before", "after"):
        target = before if write == "before" else after
        target.append(t.BufferStore(y, t.FloatImm("float32", 0), [0]))
    if opaque:
        before.append(t.Evaluate(t.call_extern("int32", "opaque")))
    group_and_writes = t.SeqStmt([*before, group_stmt, *after]) if before or after else group_stmt
    if parent_loop:
        k = t.Var("k", "int32")
        group_and_writes = t.For(k, 0, 2, t.ForKind.SERIAL, group_and_writes)
    s_alloc = t.IfThenElse(t.IntImm("bool", 0), t.AllocBuffer(s), None) if conditional_allocation else t.AllocBuffer(s)
    prefix = [t.AllocBuffer(control), t.BufferStore(control, t.IntImm("int32", 1), [0])] if control is not None else []
    allocated = t.SeqStmt([*prefix, s_alloc, t.AllocBuffer(z), group_and_writes])
    thread = t.IterVar(tvm.ir.Range(0, n), tx, t.IterVar.ThreadIndex, "threadIdx.x")
    func = t.PrimFunc([a.data, y.data], t.AttrStmt(thread, "thread_extent", n, allocated),
                     buffer_map={a.data: a, y.data: y})
    root = extract_structure(func.body)
    inventory = DefinitionInventory(root)
    group = next(node for node in inventory.nodes.values() if node.statement.same_as(group_stmt))
    definitions, stores = [], []
    env = ExpressionContext({})
    env.bind_range(i, tvm.ir.Range.from_min_extent(0, n))
    env.bind_range(tx, tvm.ir.Range.from_min_extent(0, n))
    if control is not None:
        env.assign_scalar(control, t.IntImm("int32", 1))
    lanes, scope = ((i, n, "parallel"),), (group.source.node_id,)
    domain = ParticipationDomain(logical_lanes=(("i", n, "parallel"),),
                                 physical_threads=(0, n), physical_binding=tx, lane_bindings=lanes)
    for node in inventory.nodes.values():
        if group.source not in inventory.ancestors[node.source]:
            continue
        stmt = node.statement
        if node.kind == "binding":
            env.bind_value(stmt.var, stmt.value, evaluation_scope=scope)
            definitions.append(ElementDefinition(stmt, env.fork(), env.definitions[stmt.var], lanes,
                                                  node.source, domain, scope))
        elif node.kind == "store":
            stores.append(ElementStatement(stmt, stmt.value, lanes, env.fork(), node.source,
                                           participation=domain, scope=scope))
    return inventory, group.source, definitions, stores


@pytest.mark.parametrize("family,count", [("basic", 1), ("aliases", 3), ("diamond", 3), ("same_name", 2)])
def test_complete_component_uses_original_definition_identities(family, count):
    inv, group, definitions, stores = fixture(family=family)
    plan = inv.prove(group, definitions, stores)
    assert len(plan.definitions) == count
    assert tuple(d.source for d in plan.definitions) == tuple(d.source for d in definitions)
    assert plan.consumers == tuple(s.source for s in stores)
    assert plan.stable_through == stores[-1].source
    if family == "same_name":
        assert not plan.definitions[0].statement.var.same_as(plan.definitions[1].statement.var)
    if family == "diamond":
        assert len(inv._ultimate(definitions[0].statement.var)) == 2


@pytest.mark.parametrize("write", ["before", "within"])
def test_possible_alias_write_before_or_within_is_not_a_noalias_proof(write):
    inv, group, definitions, stores = fixture(write=write)
    with pytest.raises(Refusal, match="possible global write"):
        inv.prove(group, definitions, stores)


def test_later_alias_write_does_not_invalidate_materialized_value():
    inv, group, definitions, stores = fixture(write="after")
    assert inv.prove(group, definitions, stores).stable_through == stores[-1].source


@pytest.mark.parametrize("external", ["evaluate", "condition", "address", "attribute"])
def test_later_nonvalue_use_is_not_hidden_by_first_two_consumers(external):
    inv, group, definitions, stores = fixture(external=external)
    with pytest.raises(Refusal, match="external or non-value"):
        inv.prove(group, definitions, stores)


@pytest.mark.parametrize("kwargs,reason", [
    ({"recurrence": True}, "on-chip read version"),
    ({"alias": True}, "preceding allocation|overlapping destination"),
    ({"partial": True}, "injective full"),
    ({"family": "duplicate"}, "duplicate deferred|unique owner"),
    ({"write": "after", "parent_loop": True}, "repeated execution scope"),
    ({"opaque": True}, "possible global write or opaque effect"),
    ({"load_predicate": True}, "predicated read"),
    ({"family": "private_parent"}, "on-chip read version"),
    ({"conditional_allocation": True}, "allocation does not dominate"),
])
def test_group_reordering_requires_explicit_stability_and_independence(kwargs, reason):
    inv, group, definitions, stores = fixture(**kwargs)
    with pytest.raises(Refusal, match=reason):
        inv.prove(group, definitions, stores)


def test_missing_consumer_is_not_a_complete_inventory():
    inv, group, definitions, stores = fixture()
    with pytest.raises(Refusal, match="external or non-value"):
        inv.prove(group, definitions, stores[:1])


@pytest.mark.parametrize("change", ["lane", "thread", "scope", "range", "witness"])
def test_equal_shapes_do_not_prove_equal_execution_domains(change):
    from tilelang import tvm
    inv, group, definitions, stores = fixture()
    d = definitions[0]
    if change == "lane":
        stores[0] = replace(stores[0], lanes=((tvm.tirx.Var("i", "int32"), 8, "parallel"),))
    elif change == "thread":
        stores[0] = replace(stores[0], participation=replace(stores[0].participation,
                            physical_binding=tvm.tirx.Var("tx", "int32")))
    elif change == "scope":
        stores[0] = replace(stores[0], scope=("another-loop",))
    elif change == "range":
        ctx = stores[0].context.fork(range_overrides={d.lanes[0][0]: tvm.ir.Range.from_min_extent(0, 4)})
        stores[0] = replace(stores[0], context=ctx)
    else:
        ctx = stores[0].context.fork()
        ctx.definitions[d.statement.var] = None
        stores[0] = replace(stores[0], context=ctx)
    with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED"):
        inv.prove(group, definitions, stores)


def test_inventory_owns_no_target_or_cost_state():
    inv, group, definitions, stores = fixture()
    before = [dict(d.context.vmap) for d in definitions]
    inv.prove(group, definitions, stores)
    assert all(list(old) == list(d.context.vmap) for old, d in zip(before, definitions))
    assert not hasattr(inv, "program")


def test_single_consumer_is_not_a_new_admission():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.definitions import DefinitionInventory
    t = tvm.tirx
    v, i = t.Var("v", "float32"), t.Var("i", "int32")
    a, b = t.decl_buffer((8,), "float32"), t.decl_buffer((8,), "float32")
    tree = extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL,
                             t.SeqStmt([t.Bind(v, t.BufferLoad(a, [i]) * 2), t.BufferStore(b, v, [i])])) )
    assert DefinitionInventory(tree).prove(tree.source, (), ()) is None


def test_address_and_control_uses_do_not_seed_value_materialization():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.definitions import DefinitionInventory
    t = tvm.tirx
    i, q, v = (t.Var(name, "int32") for name in ("i", "q", "v"))
    a, b = (t.decl_buffer((8,), "int32", name=name) for name in ("a", "b"))
    tree = extract_structure(t.For(i, 0, 8, t.ForKind.PARALLEL, t.SeqStmt([
        t.Bind(q, i + 0), t.Bind(v, t.BufferLoad(a, [q])),
        t.BufferStore(b, t.Select(v > 0, v, 0), [q])
    ])))
    inv = DefinitionInventory(tree)
    assert not inv.candidates(tree.source)
    assert inv.pure_address_binding(q)
    assert not inv.memory_free_binding(v)


@pytest.mark.parametrize("family,expected,aliases", [
    ("basic", {"mul": 8, "add": 8, "sub": 8}, 0),
    ("aliases", {"mul": 8, "add": 8, "sub": 8}, 2),
    ("diamond", {"mul": 24, "add": 8, "sub": 8}, 0),
    ("same_name", {"mul": 16, "add": 8, "sub": 8}, 0),
])
def test_work_projection_does_not_reexpand_materialized_parents(family, expected, aliases):
    from collections import Counter
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.definitions import DefinitionProjection
    from tilesight_for_tilelang.semantics.operations import _count_ops
    inv, group, definitions, stores = fixture(family=family)
    plan = inv.prove(group, definitions, stores)
    projection, counts, read_count, alias_count = DefinitionProjection(plan), Counter(), 0, 0

    def count(raw, context):
        nonlocal read_count
        projected = context.with_value_operands(projection)
        value = projected.subst(raw, preserve_evaluation=True)
        loads = []
        tvm.tirx.stmt_functor.post_order_visit(value, lambda node: loads.append(node)
                                             if isinstance(node, tvm.tirx.BufferLoad) else None)
        read_count += len(loads) * 8
        work, _dtype = _count_ops(value, projected)
        for name, number, _engine in work:
            counts[name] += number * 8
        return value, work

    for definition in plan.definitions:
        value, work = count(definition.statement.value, definition.context)
        if isinstance(value, tvm.tirx.Var):
            assert not work
            alias_count += 1
    for store in stores:
        count(store.value, store.context)
    assert dict(counts) == expected
    assert alias_count == aliases
    assert read_count == (16 if family == "same_name" else 8)
    # Normal expression/address reasoning is unchanged outside work projection.
    loads = []
    tvm.tirx.stmt_functor.post_order_visit(stores[0].context.subst(stores[0].value),
        lambda node: loads.append(node) if isinstance(node, tvm.tirx.BufferLoad) else None)
    assert loads


@pytest.mark.parametrize("bad", ["witness", "dtype", "source_symbol", "duplicate"])
def test_work_projection_does_not_accept_caller_supplied_symbols(bad):
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.contracts import DefinitionOperand
    _inv, _group, definitions, stores = fixture()
    record = definitions[0]
    var, witness = record.statement.var, record.definition
    symbol = tvm.tirx.Var("logical", "int32" if bad == "dtype" else "float32")
    if bad == "witness":
        witness = None
    if bad == "source_symbol":
        symbol = var
    operand = DefinitionOperand(var, witness, symbol)
    with pytest.raises(Refusal, match="EXPRESSION_DEFINITION_UNSUPPORTED"):
        stores[0].context.with_value_operands((operand, operand) if bad == "duplicate" else (operand,))


def test_projection_never_reuses_a_source_parameter_or_an_independent_value():
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.definitions import DefinitionProjection
    from tilesight_for_tilelang.semantics.operations import _count_ops
    inv, group, definitions, stores = fixture(family="same_name")
    projection = DefinitionProjection(inv.prove(group, definitions, stores))
    values = projection.for_context(stores[0].context)
    assert len(values) == 2 and not values[0].symbol.same_as(values[1].symbol)
    p = tvm.tirx.Var("definition_value", "float32")
    context = stores[0].context.with_value_operands(projection)
    v, w = (d.statement.var for d in definitions)
    for expression in (v - p, v - w):
        assert dict((name, count) for name, count, _engine in _count_ops(expression, context)[0]) == {"sub": 1}
    assert all(not p.same_as(value.symbol) for value in values)


@pytest.mark.parametrize("missing", [False, True])
def test_projection_rejects_changed_definition_witness(missing):
    from tilesight_for_tilelang.semantics.definitions import DefinitionProjection
    inv, group, definitions, stores = fixture()
    projection = DefinitionProjection(inv.prove(group, definitions, stores))
    ctx = stores[0].context.fork()
    var = definitions[0].statement.var
    if missing:
        del ctx.definitions[var]
    else:
        ctx.definitions[var] = None
    with pytest.raises(Refusal, match="does not match|missing this occurrence"):
        ctx.with_value_operands(projection)


def test_binding_outside_group_with_later_external_use_is_not_admitted():
    """Lexically valid: the binding encloses both the group and later use."""
    from tilelang import tvm
    from tilesight_for_tilelang.semantics.structure import extract_structure
    from tilesight_for_tilelang.semantics.definitions import DefinitionInventory
    t = tvm.tirx
    v, i = t.Var("v", "float32"), t.Var("i", "int32")
    a = t.decl_buffer((1,), "float32")
    s, z = (t.decl_buffer((8,), "float32", scope="shared", name=n) for n in ("s", "z"))
    group = t.For(i, 0, 8, t.ForKind.PARALLEL, t.SeqStmt([
        t.BufferStore(s, v + 1, [i]), t.BufferStore(z, v - 1, [i])]))
    root = extract_structure(t.SeqStmt([t.AllocBuffer(s), t.AllocBuffer(z),
        t.Bind(v, t.BufferLoad(a, [0]) * 2), group, t.Evaluate(v)]))
    inv = DefinitionInventory(root)
    source = next(node.source for node in inv.nodes.values() if node.statement.same_as(group))
    assert len(inv._ultimate(v)) == 3
    assert any(use.role == "external" and source not in inv.ancestors[use.source]
               for use in inv.uses[v])
    # Outside definitions cannot be claimed by this same-domain group at all.
    assert inv.prove(source, (), ()) is None


@pytest.mark.parametrize("case_id", ["batchnorm-infer-f16-c256-s8192", "mamba-state-passing"])
def test_actual_planned_groups_keep_identity_and_existing_refusal(case_id):
    from tools.tileops_cases.core import build_source, load_suite
    from tilesight_for_tilelang.capture import capture
    from tilesight_for_tilelang.semantics.analyze import _Walker
    from tilesight_for_tilelang.semantics.definitions import DefinitionInventory

    class ObservedWalker(_Walker):
        """Read-only observer: collect actual records without changing emission."""
        def __init__(self, *args):
            super().__init__(*args)
            self.inventory, self.plans = DefinitionInventory(self.structure), []

        def _flatten(self, node, cond, lanes, stores, actor=None, *, validated=False, definitions=None):
            top = definitions is None
            if top:
                definitions = []
            super()._flatten(node, cond, lanes, stores, actor, validated=validated, definitions=definitions)
            if top:
                self.plans.append(self.inventory.prove(node.source, definitions, stores))

    suite, _snapshot = load_suite()
    case = next(case for case in suite["cases"] if case["id"] == case_id)
    jit, prim = build_source(case)
    captured = capture(prim, target_arch="sm_90a", pass_configs=dict(getattr(jit, "pass_configs", None) or {}))
    walker = ObservedWalker(captured.planned, captured, {})
    with pytest.raises(Refusal, match="ACCESS_REGION_UNSUPPORTED.*full on-chip address coverage"):
        walker.walk()
    plans = [plan for plan in walker.plans if plan is not None]
    if case_id.startswith("batchnorm"):
        assert len(plans) == 1
        assert len(plans[0].definitions) == 1 and len(plans[0].consumers) == 2
        definition = plans[0].definitions[0]
        assert definition.statement.var.name == "sc"
        assert definition.participation.physical_threads == (0, 128)
        assert [(n, kind) for _v, n, kind in definition.lanes] == [(2, "serial")]
    else:
        assert walker.plans and not plans  # No candidate, not a new Mamba admission.
