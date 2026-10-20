"""Definitions have one original witness and one execution-scope contract."""
from dataclasses import replace

import pytest
from conftest import needs_tilelang
from test_source_invocations import native
from test_source_hydration import walk
from test_source_scopes import interpret
from tilesight_for_tilelang.errors import Refusal
from tilesight_for_tilelang.semantics.contracts import ExecutionAxis, SourceRef
from tilesight_for_tilelang.semantics.dependencies.evaluation_scope import binding_context, scope_for

pytestmark = needs_tilelang


def test_binding_created_once_and_original_alias_parents_survive(monkeypatch):
    _, t, Context, extract, _ = native()
    a, b = t.Var("a", "int32"), t.Var("b", "int32")
    tree = extract(t.SeqStmt([t.Bind(a, t.IntImm("int32", 3)), t.Bind(b, a + 1), t.Evaluate(b)]))
    original, created = Context._definition, []
    def tracked(self, *args, **kwargs):
        definition = original(self, *args, **kwargs)
        created.append(definition)
        return definition
    monkeypatch.setattr(Context, "_definition", tracked)
    root = interpret(tree, Context({}))
    bindings = [n for n in walk(root) if n.kind == "binding"]
    use = [n for n in walk(root) if n.kind == "evaluate"][0]
    assert len(created) == 2
    assert bindings[0].binding_output.definition is created[0]
    assert bindings[1].binding_output.definition is created[1]
    assert created[1].parents == (created[0],)
    assert created[1].parents[0] is created[0]
    assert use.domain.expression_context.definitions[b] is created[1]
    assert created[1].scope == scope_for(use.domain)
    # Population must install the same objects, without evaluating another RHS.
    def forbidden(*args, **kwargs):
        pytest.fail("population must not construct a definition")
    monkeypatch.setattr(Context, "_definition", forbidden)
    saved = binding_context(bindings[1])
    assert saved.definitions[b] is created[1] and saved.definitions[a] is created[0]
    assert b not in bindings[1].domain.expression_context.vmap


@pytest.mark.parametrize("form", ["block", "body_contract"])
def test_scoped_binding_restores_shadowed_identity(form):
    _, t, Context, extract, _ = native()
    v = t.Var("v", "int32")
    ctx = Context({})
    ctx.bind_value(v, t.IntImm("int32", 2))
    outer = ctx.definitions[v]
    if form == "block":
        block = t.SBlock([], [], [], "lexical",
                         t.SeqStmt([t.Bind(v, t.IntImm("int32", 7)), t.Evaluate(v)]))
        tree = extract(t.SeqStmt([t.SBlockRealize([], t.const(True, "bool"), block), t.Evaluate(v)]))
    else:
        # This TileLang's tirx has Bind, not LetStmt. Exercise the existing
        # body-bearing StatementNode contract without claiming a new TIR form.
        tree = extract(t.SeqStmt([t.Bind(v, t.IntImm("int32", 7)), t.Evaluate(v)]))
        first = tree.children[0][1]
        first = replace(first, children=(("body", extract(t.Evaluate(v), first.source.path + ("body",))),))
        tree = replace(tree, children=((tree.children[0][0], first), *tree.children[1:]))
    root = interpret(tree, ctx)
    binding = next(n for n in walk(root) if n.kind == "binding")
    uses = [n for n in walk(root) if n.kind == "evaluate"]
    assert uses[0].domain.expression_context.definitions[v] is binding.binding_output.definition
    assert uses[1].domain.expression_context.definitions[v] is outer
    assert ctx.definitions[v] is outer


def test_scalar_update_preserves_old_definition_and_raw_parent():
    _, t, Context, extract, _ = native()
    s = t.decl_buffer((1,), "int32", name="s", scope="local.var")
    a = t.Var("a", "int32")
    read = t.BufferLoad(s, [0])
    root = interpret(extract(t.SeqStmt([t.BufferStore(s, 2, [0]), t.Bind(a, read),
        t.BufferStore(s, read + 5, [0]), t.Evaluate(a + read)])), Context({}))
    binding = next(n for n in walk(root) if n.kind == "binding")
    use = next(n for n in walk(root) if n.kind == "evaluate")
    old = binding.domain.expression_context.definitions[s.data]
    alias = binding.binding_output.definition
    new = use.domain.expression_context.definitions[s.data]
    assert alias.parents[0] is old and new.parents[0] is old
    assert int(old.value) == 2
    assert int(use.domain.expression_context.analyzer.simplify(new.value)) == 7
    assert use.domain.expression_context.definitions[a] is alias
    assert new.scope == scope_for(use.domain)


def test_same_source_in_different_domains_does_not_share_witness():
    tvm, t, Context, extract, _ = native()
    bx, v = t.Var("bx", "int32"), t.Var("v", "int32")
    axis = t.IterVar(tvm.ir.Range(0, 4), bx, t.IterVar.ThreadIndex, "blockIdx.x")
    root = interpret(extract(t.AttrStmt(axis, "thread_extent", 4,
        t.IfThenElse(bx != 2, t.SeqStmt([t.Bind(v, bx + 1), t.Evaluate(v)]), None))), Context({}))
    bindings = [n for n in walk(root) if n.binding_output is not None]
    assert len(bindings) == 2 and bindings[0].source == bindings[1].source
    a, b = [n.binding_output.definition for n in bindings]
    assert a is not b and a.scope != b.scope


def test_selected_slot_scope_survives_eliminated_axis():
    _, t, Context, extract, _ = native()
    k, s, v = (t.Var(name, "int32") for name in ("k", "s", "v"))
    root = interpret(extract(t.For(k, 0, 8, t.ForKind.SERIAL,
        t.For(s, 0, 3, t.ForKind.SERIAL, t.IfThenElse(t.EQ(s, k % 3),
            t.SeqStmt([t.Bind(v, s + 1), t.Evaluate(v)]), None)))), Context({}))
    binding = next(n for n in walk(root) if n.binding_output is not None)
    use = next(n for n in walk(root) if n.kind == "evaluate" and n.measure is not None)
    assert len(binding.domain.axes) == 1 and len(binding.domain.selections) == 1
    assert binding.binding_output.definition.scope == scope_for(use.domain)
    assert scope_for(binding.domain) != scope_for(replace(binding.domain, selections=()))


def test_scope_ranges_ignore_insertion_order_but_not_original_variable_identity():
    tvm, t, Context, _, _ = native()
    from tilesight_for_tilelang.semantics.dependencies.recursive import root_domain
    a, b = t.Var("same", "int32"), t.Var("same", "int32")
    first, second = Context({}), Context({})
    for ctx, variables in ((first, (a, b)), (second, (b, a))):
        for v in variables:
            ctx.bind_range(v, tvm.ir.Range(0, 4))
    assert scope_for(root_domain(first)) == scope_for(root_domain(second))
    other = Context({})
    other.bind_range(t.Var("same", "int32"), tvm.ir.Range(0, 4))
    other.bind_range(t.Var("same", "int32"), tvm.ir.Range(0, 4))
    assert scope_for(root_domain(first)) != scope_for(root_domain(other))
    domain = root_domain(first)
    assert scope_for(domain) == scope_for(replace(domain, predicates=(t.const(True, "bool"),)))
    # a<4 is provable under the range, but remains an original execution guard.
    assert scope_for(domain) != scope_for(replace(domain, predicates=(a < 4,)))


@pytest.mark.parametrize("kind", ["guard", "participant", "loop", "selection"])
def test_actual_definition_domain_validator_rejects_scope_changes(kind):
    from test_expression_domains import setup, prefix
    from tilesight_for_tilelang.semantics.expression_domains import ExpressionDomains
    from tilesight_for_tilelang.semantics.dependencies.recursive import root_domain
    from tilesight_for_tilelang.semantics.contracts import SelectorBinding
    t, walker, i, a, lanes = setup()
    domain = root_domain(walker.env)
    v = t.Var("value", "float32")
    walker.env.bind_value(v, prefix(t, i, a), evaluation_scope=scope_for(domain))
    definitions = walker.env.definition_refs(v)
    use = ExpressionDomains(walker.env.subst(v, preserve_evaluation=True), lanes, walker.env)
    use.validate_definitions(definitions, scope_for(domain))
    if kind == "guard":
        other = replace(domain, predicates=(i < 256,))
    elif kind == "selection":
        other = replace(domain, selections=(SelectorBinding(SourceRef(("slot",)), i, 0, 256, i),))
    else:
        axis = ExecutionAxis(SourceRef((kind,)), i, 0, 256,
                             "thread" if kind == "participant" else "temporal",
                             "threadIdx.x" if kind == "participant" else None)
        other = replace(domain, axes=(axis,))
    with pytest.raises(Refusal, match="different execution scopes"):
        use.validate_definitions(definitions, scope_for(other))


def test_element_definition_consumer_accepts_matching_scope_and_rejects_changed_guard(monkeypatch):
    from test_recursive_value_materialization import case
    from tilesight_for_tilelang.semantics.materialization import value_operands
    walker, adapter, source = case()
    captured, = adapter.values.produced.values()
    scope = captured.record.scope
    monkeypatch.setattr(walker, '_evaluation_scope', lambda actor: scope)
    inputs = value_operands(walker, (captured,), None, captured.record.lanes)
    assert len(inputs) == 1 and inputs[0][0] == captured.value.buffer.name
    var = captured.record.lanes[0][0]
    scope = replace(scope, predicates=scope.predicates + (var < 8,))
    with pytest.raises(Refusal, match="different evaluation domain"):
        value_operands(walker, (captured,), None, captured.record.lanes)


@pytest.mark.parametrize("pointer", [False, True])
def test_unresolved_bindings_have_no_successful_output(pointer):
    _, t, Context, extract, _ = native()
    var = t.Var("v", "handle" if pointer else "int32")
    value = t.Var("p", "handle") if pointer else t.call_extern("int32", "unknown")
    root = interpret(extract(t.Bind(var, value)), Context({}))
    assert root.binding_output is None and root.gaps
    with pytest.raises(ValueError, match="no successful"):
        binding_context(root)
    sequence = interpret(extract(t.SeqStmt([t.Bind(var, value), t.Evaluate(1)])), Context({}))
    use = next(n for n in walk(sequence) if n.kind == "evaluate")
    expected = "pointer_binding_retained_for_escape_inventory" if pointer else "lexical_value_not_interpreted:"
    assert any(gap.startswith(expected) for gap in use.gaps)
