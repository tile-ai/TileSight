"""Definition/reference contracts, independent of kernel names and cost fitting."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_vnext_phase0_contracts import _valid_bundle
from tilesight_for_tilelang.lowering.work import _expression_histogram
from tilesight_for_tilelang.semantic_values import SemanticValueIndex
from tilesight_for_tilelang.source_semantics import SourceSemanticIndex
from tilesight_for_tilelang.vnext_schema import (
    ValueExpressionFact,
    VariableDefinitionFact,
)


def sample():
    semantic = _valid_bundle().semantic
    template = semantic.operations[0]
    source, occurrences = template.source, template.occurrence_ids

    def expr(name, opcode, operands=(), literal=None, definition=None):
        cls = (
            "literal"
            if literal is not None
            else "reference"
            if opcode.startswith("var:")
            else "compute"
        )
        return ValueExpressionFact(
            name,
            name,
            source,
            occurrences,
            "value",
            opcode,
            "int32",
            cls,
            operands,
            literal,
            definition_id=definition,
        )

    expressions = (
        expr("a", "var:a"),
        expr("one", "intimm", literal=1),
        expr("add", "add", ("a", "one")),
        expr("ref1", "var:t", ("add",), definition="def:t"),
        expr("ref2", "var:t", ("add",), definition="def:t"),
        expr("mul", "mul", ("ref1", "one")),
        expr("sub", "sub", ("ref2", "one")),
    )
    ops = tuple(
        replace(
            template,
            id=name,
            stable_id=name,
            kind="arithmetic",
            value_root_ids=(root,),
            access_ids=(),
            primitive_identity=None,
            call_identity=None,
            primitive_payload=None,
            call_occurrence_id=None,
            side_effect_status=effect,
        )
        for name, root, effect in (
            ("def_op", "add", "pure"),
            ("consumer1", "mul", "write"),
            ("consumer2", "sub", "write"),
        )
    )
    definition = VariableDefinitionFact(
        "def:t",
        "def:t",
        source,
        occurrences,
        "t",
        "bind",
        "add",
        "def_op",
        template.region_id,
        template.domain_id,
    )
    return replace(
        semantic,
        expressions=expressions,
        operations=ops,
        variable_definitions=(definition,),
        accesses=(),
        calls=(),
        controls=(),
        loops=(),
        annotations=(),
        layouts=(),
    )


def test_references_cost_once_and_keep_dependencies():
    semantic = sample()
    index = SemanticValueIndex(semantic)
    facts = SimpleNamespace(
        semantic=semantic, expressions=dict(index.expressions), accesses={}
    )
    assert [_expression_histogram(op, facts) for op in semantic.operations] == [
        (("arithmetic", "add", "int32", 1),),
        (("arithmetic", "mul", "int32", 1),),
        (("arithmetic", "sub", "int32", 1),),
    ]
    assert index.required_owner_operations("consumer1") == ("def_op",)
    assert index.required_owner_operations("consumer2") == ("def_op",)
    assert set(index.references_to("def:t")) == {"ref1", "ref2"}


def test_local_identity_precedes_external_parameter_name():
    semantic = sample()
    assert (
        SourceSemanticIndex(semantic).evaluate_expression("ref1", {"a": 3, "t": 999})
        == 4
    )


def test_unused_pure_definition_is_not_charged():
    semantic = sample()
    semantic = replace(semantic, operations=(semantic.operations[0],))
    index = SemanticValueIndex(semantic)
    assert index.unused_definition_operation_ids() == {"def_op"}
    assert not index.live_definition_ids()


@pytest.mark.parametrize(
    "field", ["condition_expr_id", "token_expr_ids", "work_assignment_expr_id"]
)
def test_control_only_use_keeps_definition_live(field):
    from tilesight_for_tilelang.vnext_schema import ControlFact

    semantic = sample()
    op = semantic.operations[0]
    values = {field: ("ref1",) if field == "token_expr_ids" else "ref1"}
    control = ControlFact(
        "control",
        "control",
        op.source,
        op.occurrence_ids,
        "wait",
        op.region_id,
        **values,
    )
    semantic = replace(semantic, operations=(op,), controls=(control,))
    index = SemanticValueIndex(semantic)
    assert not index.unused_definition_operation_ids()
    assert index.owner_operations_for_roots(index.control_roots(control)) == ("def_op",)


def test_exact_pure_sfu_call_can_be_unused():
    from tilesight_for_tilelang.vnext_schema import PrimitiveCallOccurrence

    semantic = sample()
    op = semantic.operations[0]
    call = PrimitiveCallOccurrence(
        "call",
        "call",
        op.source,
        op.occurrence_ids,
        "test.surface",
        "tirx.exp2",
        "tirx.exp2",
        result_expr_ids=("add",),
        effect_set=("sfu",),
        resolution="exact",
    )
    semantic = replace(semantic, operations=(op,), calls=(call,))
    assert SemanticValueIndex(semantic).unused_definition_operation_ids() == {"def_op"}


def test_unknown_rhs_is_not_discarded():
    semantic = sample()
    semantic = replace(
        semantic,
        operations=(semantic.operations[0],),
        expressions=tuple(
            replace(e, expression_class="unknown") if e.id == "add" else e
            for e in semantic.expressions
        ),
    )
    assert not SemanticValueIndex(semantic).unused_definition_operation_ids()


def test_independent_equal_expressions_are_not_global_cse():
    semantic = sample()
    e = replace(semantic.expressions[2], id="add2", stable_id="add2")
    op = replace(semantic.operations[1], value_root_ids=("add2",))
    semantic = replace(
        semantic,
        expressions=(*semantic.expressions, e),
        operations=(semantic.operations[0], op, semantic.operations[2]),
    )
    index = SemanticValueIndex(semantic)
    assert "add2" in index.owned_compute_nodes(op.id)
    assert "add" in index.owned_compute_nodes("def_op")


def test_dangling_definition_fails_lookup():
    semantic = sample()
    semantic = replace(semantic, variable_definitions=())
    with pytest.raises(KeyError):
        SemanticValueIndex(semantic)


def test_shared_call_root_has_one_owner():
    semantic = sample()
    call = replace(
        semantic.operations[1],
        id="call",
        stable_id="call",
        value_root_ids=("add",),
        call_identity="some.effect",
    )
    semantic = replace(semantic, operations=(call, *semantic.operations))
    index = SemanticValueIndex(semantic)
    assert index.owned_compute_nodes("def_op") == ()
    assert "add" in index.owned_compute_nodes("call")
    assert "call" in index.required_owner_operations("def_op")


def test_atomic_arguments_and_wrapper_are_charged_exactly_once():
    from tilesight_for_tilelang.lowering.work import TileLangSemanticInterpreter
    from tilesight_for_tilelang.source_work import _SemanticWorkFacts

    semantic = sample()
    atomic_expr = replace(
        semantic.expressions[2],
        id="atomic",
        stable_id="atomic",
        opcode="tl.atomic_add",
        operand_ids=("add",),
    )
    wrapped = replace(
        atomic_expr,
        id="wrapped",
        stable_id="wrapped",
        opcode="mul",
        operand_ids=("atomic", "one"),
    )
    atomic_op = replace(
        semantic.operations[1],
        id="atomic_op",
        stable_id="atomic_op",
        kind="atomic",
        value_root_ids=("atomic",),
        domain_id=None,
    )
    definition_op = replace(
        semantic.operations[0], value_root_ids=("wrapped",), domain_id=None
    )
    definition = replace(
        semantic.variable_definitions[0], value_expr_id="wrapped", domain_id=None
    )
    expressions = tuple(
        replace(e, operand_ids=("wrapped",)) if e.definition_id else e
        for e in semantic.expressions
    )
    semantic = replace(
        semantic,
        operations=(atomic_op, definition_op, *semantic.operations[1:]),
        variable_definitions=(definition,),
        expressions=(*expressions, atomic_expr, wrapped),
    )
    facts = _SemanticWorkFacts(semantic, {})
    work = TileLangSemanticInterpreter()._atomic(atomic_op, facts, {}, frozenset())
    assert work.compute.status == "complete"
    assert work.compute.value.flops == 2
    signature = dict(work.compute.value.attrs)["tl.work.expression_signature"]
    assert {row[1] for row in signature} == {"atomic_add_ideal", "add"}
    assert _expression_histogram(definition_op, facts) == (
        ("arithmetic", "mul", "int32", 1),
    )
    from tilesight_for_tilelang.vnext_schema import (
        PrimitiveArgument,
        PrimitiveCallPayload,
    )

    statement = replace(
        atomic_op,
        value_root_ids=(),
        primitive_payload=PrimitiveCallPayload(
            "test", "tl.atomic_add", (PrimitiveArgument("value", "input", ("add",)),)
        ),
    )
    statement_semantic = replace(
        semantic, operations=(statement, *semantic.operations[1:])
    )
    statement_work = TileLangSemanticInterpreter()._atomic(
        statement, _SemanticWorkFacts(statement_semantic, {}), {}, frozenset()
    )
    assert statement_work.compute.value.flops == 2


def tvm_fixture(*, kind="bind", shadow=False):
    pytest.importorskip("tilelang")
    from tvm import tirx

    output = tirx.decl_buffer((1,), "int32", name="output")
    p = tirx.Var("p", "int32")
    x = tirx.Var("same", "int32")
    inner = tirx.Var("same", "int32")
    store = tirx.BufferStore(output, x + x, [0])
    if kind == "let":
        if not hasattr(tirx, "LetStmt"):
            pytest.skip("pinned TileLang TIRX has Bind, not LetStmt")
        body = tirx.LetStmt(x, p + 1, store)
    elif shadow:
        body = tirx.SeqStmt(
            [
                tirx.Bind(x, p + 1),
                tirx.IfThenElse(
                    p > 0,
                    tirx.SeqStmt(
                        [tirx.Bind(inner, p + 2), tirx.BufferStore(output, inner, [0])]
                    ),
                    None,
                ),
                store,
            ]
        )
    else:
        body = tirx.SeqStmt([tirx.Bind(x, p + 1), store])
    return tirx.PrimFunc([p, output.data], body, buffer_map={output.data: output})


@pytest.mark.parametrize(
    "kind,shadow", [("bind", False), ("let", False), ("bind", True)]
)
def test_real_tir_bindings_roundtrip_and_scope(kind, shadow):
    from tilesight_for_tilelang.vnext_api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.vnext_codec import (
        decode_analysis_plan_bundle,
        encode_analysis_plan_bundle,
    )

    prim = tvm_fixture(kind=kind, shadow=shadow)
    _, _, bundle = analyze_semantic_primfunc_vnext(
        prim, kernel_id="arbitrary", target_arch="sm_90a"
    )
    semantic = bundle.semantic
    index = SemanticValueIndex(semantic)
    assert len(index.definitions) == (2 if shadow else 1)
    for expression in semantic.expressions:
        if expression.definition_id:
            d = index.definition(expression.definition_id)
            assert expression.operand_ids == (d.value_expr_id,)
    encoded = encode_analysis_plan_bundle(bundle)
    assert encode_analysis_plan_bundle(decode_analysis_plan_bundle(encoded)) == encoded
    _, _, again = analyze_semantic_primfunc_vnext(
        prim, kernel_id="arbitrary", target_arch="sm_90a"
    )
    assert encode_analysis_plan_bundle(again) == encoded
    if shadow:
        definitions = tuple(index.definitions.values())
        refs = [e.definition_id for e in semantic.expressions if e.definition_id]
        assert refs[-2:] == [definitions[0].id] * 2


def test_real_source_normalization_is_auditable():
    from tilesight_for_tilelang.source_dag import build_source_dag

    source = build_source_dag(tvm_fixture(), kernel_id="no-family")
    assert source.normalization.pass_name == "tvm.tirx.transform.Simplify"
    assert source.normalization.original_script
    assert source.normalization.analyzed_script


@pytest.mark.parametrize("extent,has_guard", [(8, False), (9, True)])
def test_real_normalization_preserves_partial_tail(extent, has_guard):
    pytest.importorskip("tilelang")
    from tvm import tirx

    from tilesight_for_tilelang.source_normalization import normalize_source_ir

    output = tirx.decl_buffer((extent,), "int32", name="out")
    i = tirx.Var("i", "int32")
    body = tirx.For(
        i, 0, extent, 2, tirx.BufferStore(output, tirx.if_then_else(i < 8, 1, 2), [i])
    )
    prim = tirx.PrimFunc([output.data], body, buffer_map={output.data: output})
    normalized, _ = normalize_source_ir(prim)
    assert ("if_then_else" in normalized.script()) == has_guard


def test_real_loop_domains_and_out_of_scope_reference():
    pytest.importorskip("tilelang")
    from tvm import tirx

    from tilesight_for_tilelang.vnext_api import analyze_semantic_primfunc_vnext

    output = tirx.decl_buffer((3,), "int32", name="out")
    p = tirx.Var("p", "int32")
    outer, inner, k = (tirx.Var(n, "int32") for n in ("tmp", "tmp", "k"))
    loop = tirx.For(
        k,
        0,
        3,
        0,
        tirx.SeqStmt(
            [tirx.Bind(inner, outer + k), tirx.BufferStore(output, inner + outer, [k])]
        ),
    )
    prim = tirx.PrimFunc(
        [p, output.data],
        tirx.SeqStmt([tirx.Bind(outer, p + 1), loop]),
        buffer_map={output.data: output},
    )
    _, _, bundle = analyze_semantic_primfunc_vnext(
        prim, kernel_id="test", target_arch="sm_90a"
    )
    defs = bundle.semantic.variable_definitions
    domains = {d.id: d for d in bundle.semantic.domains}
    assert defs[0].domain_id is None
    assert domains[defs[1].domain_id].shape == (3,)
    malformed = tirx.PrimFunc(
        [p, output.data],
        tirx.SeqStmt([loop, tirx.BufferStore(output, inner, [0])]),
        buffer_map={output.data: output},
    )
    _, _, unresolved = analyze_semantic_primfunc_vnext(
        malformed, kernel_id="invalid-scope", target_arch="sm_90a"
    )
    assert unresolved.semantic.coverage_state != "complete"


@pytest.mark.parametrize("data_dependent", [False, True])
def test_normalization_keeps_causal_and_data_dependent_conditions(data_dependent):
    pytest.importorskip("tilelang")
    from tvm import tirx

    from tilesight_for_tilelang.source_normalization import normalize_source_ir

    output = tirx.decl_buffer((8, 8), "int32", name="out")
    inp = tirx.decl_buffer((8,), "int32", name="inp")
    i, j = tirx.Var("i", "int32"), tirx.Var("j", "int32")
    condition = tirx.BufferLoad(inp, [i]) > 0 if data_dependent else j <= i
    store = tirx.BufferStore(output, tirx.if_then_else(condition, 1, 2), [i, j])
    body = tirx.For(i, 0, 8, 2, tirx.For(j, 0, 8, 2, store))
    prim = tirx.PrimFunc(
        [inp.data, output.data], body, buffer_map={inp.data: inp, output.data: output}
    )
    normalized, _ = normalize_source_ir(prim)
    assert "if_then_else" in normalized.script()


def test_table_json_and_compute_ownership_are_deterministic():
    import json

    semantic = sample()
    a, b = SemanticValueIndex(semantic), SemanticValueIndex(semantic)
    assert json.dumps(a.payload(), sort_keys=True) == json.dumps(
        b.payload(), sort_keys=True
    )
    assert a.owned_compute_nodes("consumer1") == b.owned_compute_nodes("consumer1")
