"""Workload values follow identity, memory state and explicit inputs."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.test_vnext_phase0_contracts import _valid_bundle
from tilesight_for_tilelang.vnext_schema import (
    BufferAccessFact,
    SemanticAxisFact,
    SemanticBufferFact,
    SemanticRegionFact,
    ValueExpressionFact,
    VariableDefinitionFact,
)
from tilesight_for_tilelang.workload_values import (
    ConcreteTensorValue,
    SourceValueError,
    WorkloadValueResolver,
    parse_input_values,
)


def fixture():
    base = _valid_bundle().semantic
    source = base.operations[0].source
    occurrence = base.operations[0].occurrence_ids
    expressions, accesses, operations, definitions, axes = [], [], [], [], []
    regions = [SemanticRegionFact("root", "root", source, occurrence, "kernel", None)]
    buffers = [
        SemanticBufferFact(
            "buf",
            "buf",
            replace(source, details={"parameter_index": 0}),
            occurrence,
            "lengths",
            (2,),
            "int32",
            "global",
            "input",
        )
    ]

    def region(name, parent="root", kind="operation"):
        regions.append(SemanticRegionFact(name, name, source, occurrence, kind, parent))
        i = next(i for i, r in enumerate(regions) if r.id == parent)
        regions[i] = replace(regions[i], child_ids=(*regions[i].child_ids, name))
        return name

    def expr(
        name, op, args=(), literal=None, details=None, definition=None, access=None
    ):
        cls = (
            "literal"
            if literal is not None
            else "reference"
            if op.startswith("var:")
            else "load"
            if access
            else "compute"
        )
        expressions.append(
            ValueExpressionFact(
                name,
                name,
                replace(source, details=details or {}),
                occurrence,
                "value",
                op,
                "int32",
                cls,
                args,
                literal,
                access_leaf_id=access,
                definition_id=definition,
            )
        )
        return name

    def memory(name, where, kind, index, value=None):
        accesses.append(
            BufferAccessFact(
                name,
                name,
                source,
                occurrence,
                "buf",
                kind,
                (index,),
                value_root_id=value,
                region_shape=(1,),
            )
        )
        operations.append(
            replace(
                base.operations[0],
                id="op:" + name,
                region_id=where,
                value_root_ids=(),
                access_ids=(name,),
                primitive_payload=None,
            )
        )
        if kind == "read":
            return expr("value:" + name, "buffer.load", access=name)

    def semantic():
        return replace(
            base,
            root_region_id="root",
            regions=tuple(regions),
            buffers=tuple(buffers),
            expressions=tuple(expressions),
            accesses=tuple(accesses),
            operations=tuple(operations),
            variable_definitions=tuple(definitions),
            axes=tuple(axes),
            loops=(),
            controls=(),
            calls=(),
        )

    return SimpleNamespace(**locals())


def test_external_identity_not_internal_display_name():
    f = fixture()
    f.expr(
        "external", "var:n", details={"external_symbol_name": "n", "parameter_index": 1}
    )
    f.expr("internal", "var:n")
    resolver = WorkloadValueResolver(f.semantic(), {"n": 7})
    assert resolver.require_count("external", "root")[0] == 7
    with pytest.raises(SourceValueError) as err:
        resolver.require_count("internal", "root")
    assert err.value.code == "SOURCE_VALUE_UNSUPPORTED"


def test_dense_input_uses_indices_and_no_shape_as_contents():
    f = fixture()
    f.expr("zero", "intimm", literal=0)
    f.expr("one", "intimm", literal=1)
    a = f.memory("a", f.region("a"), "read", "zero")
    b = f.memory("b", f.region("b"), "read", "one")
    semantic = f.semantic()
    with pytest.raises(SourceValueError) as error:
        WorkloadValueResolver(semantic).require_count(a, "a")
    assert error.value.code == "SOURCE_INPUT_REQUIRED"
    assert error.value.details["required_inputs"] == ("lengths",)
    parameters, tensors, _ = parse_input_values(
        semantic,
        {},
        {
            "lengths": {"kind": "tensor", "shape": [2], "values": [12, 30]},
        },
    )
    resolver = WorkloadValueResolver(semantic, parameters, tensors)
    assert resolver.require_count(a, "a")[0] == 12
    assert resolver.require_count(b, "b")[0] == 30


def test_concrete_input_snapshot_does_not_alias_caller_lists():
    f = fixture()
    supplied = {"lengths": {"kind": "tensor", "shape": [2], "values": [12, 30]}}
    _, tensors, records = parse_input_values(f.semantic(), {}, supplied)
    supplied["lengths"]["shape"][0] = 99
    supplied["lengths"]["values"][0] = 99
    assert tensors["buf"].shape == (2,)
    assert tensors["buf"].values == (12, 30)
    assert records[0]["description"]["shape"] == [2]
    assert records[0]["description"]["values"] == [12, 30]


def test_supplied_input_does_not_hide_unsupported_value_operation():
    f = fixture()
    f.expr("zero", "intimm", literal=0)
    value = f.memory("read", f.region("read"), "read", "zero")
    f.expr("unknown-result", "unmodeled.value.transform", (value,))
    parameters, tensors, _ = parse_input_values(
        f.semantic(), {},
        {"lengths": {"kind": "tensor", "shape": [2], "values": [12, 30]}},
    )
    with pytest.raises(SourceValueError) as error:
        WorkloadValueResolver(f.semantic(), parameters, tensors).require_count(
            "unknown-result", "read"
        )
    assert error.value.code == "SOURCE_VALUE_UNSUPPORTED"


def test_reaching_write_and_definition_use_site():
    f = fixture()
    for name, n in [("zero", 0), ("seven", 7), ("nine", 9)]:
        f.expr(name, "intimm", literal=n)
    first = f.memory("initial", f.region("initial"), "read", "zero")
    f.memory("write", f.region("write"), "write", "zero", "seven")
    second = f.memory("after", f.region("after"), "read", "zero")
    f.memory("update", f.region("update"), "write", "zero", "nine")
    third = f.memory("last", f.region("last"), "read", "zero")
    f.definitions.append(
        VariableDefinitionFact(
            "d",
            "d",
            f.source,
            f.occurrence,
            "saved",
            "bind",
            second,
            "op:after",
            "after",
            None,
        )
    )
    f.expr("ref", "var:saved", (second,), definition="d")
    resolver = WorkloadValueResolver(
        f.semantic(), tensors={"buf": ConcreteTensorValue((2,), (3,), True)}
    )
    assert resolver.evaluate(first, "initial").exact == 3
    assert resolver.evaluate(second, "after").exact == 7
    assert resolver.evaluate(third, "last").exact == 9
    assert resolver.evaluate("ref", "last").exact == 7


def test_loop_update_invalidates_initialization_from_outside_loop():
    f = fixture()
    f.expr("zero", "intimm", literal=0)
    f.expr("one", "intimm", literal=1)
    f.memory("init", f.region("init"), "write", "zero", "one")
    f.region("loop", kind="loop")
    read = f.memory("r", f.region("read", "loop"), "read", "zero")
    f.memory("update", f.region("update", "loop"), "write", "zero", "zero")
    assert (
        WorkloadValueResolver(f.semantic()).evaluate(read, "read").reason
        == "loop_carried_state"
    )


def test_clipped_unknown_state_yields_explicit_maximum_workload():
    f = fixture()
    f.expr("zero", "intimm", literal=0)
    f.expr("cap", "intimm", literal=4096)
    f.expr("block", "intimm", literal=1024)
    f.expr("rounding", "intimm", literal=1023)
    read = f.memory("r", f.region("read"), "read", "zero")
    f.expr("clip", "min", (read, "cap"))
    f.expr("rounded", "add", ("clip", "rounding"))
    f.expr("count", "floordiv", ("rounded", "block"))
    selected, proof, policy = WorkloadValueResolver(f.semantic()).require_count(
        "count", "read"
    )
    assert (selected, policy, proof.upper) == (4, "maximum_workload", 4)
    assert "lengths" in proof.inputs


def test_single_iteration_axis_uses_actual_nonzero_start():
    f = fixture()
    f.axes.append(
        SemanticAxisFact(
            "axis",
            "axis",
            replace(f.source, details={"axis_min": 11}),
            f.occurrence,
            "i",
            1,
            "serial",
        )
    )
    f.expr("i", "var:i", details={"bound_axis_fact_id": "axis"})
    assert (
        WorkloadValueResolver(f.semantic(), {"i": 99}).evaluate("i", "root").exact == 11
    )


def test_lazy_select_does_not_require_dead_value():
    f = fixture()
    f.expr("true", "intimm", literal=1)
    f.expr("known", "intimm", literal=8)
    f.expr("unknown", "var:unknown")
    f.expr("select", "select", ("true", "known", "unknown"))
    assert WorkloadValueResolver(f.semantic()).require_count("select", "root")[0] == 8


def test_input_cannot_bind_workspace_or_guess_names():
    f = fixture()
    with pytest.raises(SourceValueError) as error:
        parse_input_values(f.semantic(), {"seq_len": 8192}, {"s_num_input": 8192})
    assert error.value.code == "SOURCE_INPUT_INVALID"
    assert parse_input_values(f.semantic(), {"seq_len": 8192}, None)[1] == {}


def test_shape_symbol_input_uses_registered_identity_not_name():
    f = fixture()
    f.expr("size", "var:unusual_extent", details={"external_symbol_name": "unusual_extent",
           "shape_parameter_index": 0, "shape_dimension": 0})
    semantic = f.semantic()
    parameters, tensors, records = parse_input_values(semantic, {}, {"unusual_extent": 8192})
    assert WorkloadValueResolver(semantic, parameters, tensors).evaluate("size", "root").exact == 8192
    assert records == (dict(name="unusual_extent", external_identity=("shape", 0, 0), value=8192),)
    for value in (True, 1.5, -1, "8192"):
        with pytest.raises(SourceValueError, match="nonnegative integer"):
            parse_input_values(semantic, {}, {"unusual_extent": value})
    with pytest.raises(SourceValueError, match="conflicting shape input"):
        parse_input_values(semantic, {"unusual_extent": 7}, {"unusual_extent": 8})
    with pytest.raises(SourceValueError, match="input shape conflicts"):
        parse_input_values(semantic, {}, {"unusual_extent": 3,
            "lengths": {"kind": "uniform_tensor", "shape": [2], "value": 0}})


def test_shape_scalar_same_name_is_rejected_before_scalar_branch():
    f = fixture()
    f.regions[0] = replace(f.regions[0], source=replace(f.source, details={
        "scalar_parameters": [{"name": "n", "index": 1, "dtype": "int32"}]}))
    f.expr("n", "var:n", details={"external_symbol_name": "n",
           "shape_parameter_index": 0, "shape_dimension": 0})
    with pytest.raises(SourceValueError, match="ambiguous external scalar"):
        parse_input_values(f.semantic(), {}, {"n": 3})
    f.expr("tensor_name", "var:lengths", details={"external_symbol_name": "lengths",
           "shape_parameter_index": 0, "shape_dimension": 1})
    with pytest.raises(SourceValueError, match="both scalar and tensor"):
        parse_input_values(f.semantic(), {}, {"lengths": 3})


def test_ambiguous_parameter_name_never_binds_multiple_identities():
    f = fixture()
    f.regions[0] = replace(
        f.regions[0],
        source=replace(
            f.source,
            details={
                "scalar_parameters": [
                    {"index": 1, "name": "n", "dtype": "int32"},
                    {"index": 2, "name": "n", "dtype": "int32"},
                ]
            },
        ),
    )
    for i in (1, 2):
        f.expr(
            f"n{i}",
            "var:n",
            details={"external_symbol_name": "n", "parameter_index": i},
        )
    for parameters, supplied in (({}, {"n": 7}), ({"n": 7}, None)):
        with pytest.raises(SourceValueError) as error:
            parse_input_values(f.semantic(), parameters, supplied)
        assert error.value.code == "SOURCE_INPUT_INVALID"
    with pytest.raises(SourceValueError):
        WorkloadValueResolver(f.semantic(), {"n": 7}).evaluate("n1", "root")


def test_condition_read_is_at_branch_entry_not_after_body_write():
    from tilesight_for_tilelang.vnext_schema import ControlFact
    from tilesight_for_tilelang.source_semantics import SourceSemanticIndex

    f = fixture()
    f.expr("zero", "intimm", literal=0)
    f.region("branch", kind="branch")
    read = f.memory("condition-read", "branch", "read", "zero")
    f.expr("test", "gt", (read, "zero"))
    f.region("yes", "branch", "branch")
    f.memory("clear", f.region("clear", "yes"), "write", "zero", "zero")
    f.region("work", "yes")
    semantic = f.semantic()
    control = ControlFact(
        "if",
        "if",
        f.source,
        f.occurrence,
        "conditional_branch",
        "branch",
        condition_expr_id="test",
        true_region_id="yes",
    )
    root = replace(
        semantic.regions[0],
        source=replace(
            f.source,
            details={
                "workload_value_schema": "1",
                "workload_parameters": {},
                "workload_input_values": {},
            },
        ),
    )
    semantic = replace(
        semantic, controls=(control,), regions=(root, *semantic.regions[1:])
    )
    index = SourceSemanticIndex(semantic)
    assert index.condition_truth("test", {}, "work") is None
    assert index.region_enabled("work", {})


def test_proved_dead_write_does_not_override_initial_state():
    from tilesight_for_tilelang.vnext_schema import ControlFact

    f = fixture()
    f.expr("zero", "intimm", literal=0)
    f.expr("seven", "intimm", literal=7)
    f.memory("init", f.region("init"), "write", "zero", "seven")
    f.region("branch", kind="branch")
    f.region("yes", "branch", "branch")
    f.memory("dead", f.region("dead", "yes"), "write", "zero", "zero")
    read = f.memory("read", f.region("read"), "read", "zero")
    semantic = replace(
        f.semantic(),
        controls=(
            ControlFact(
                "if",
                "if",
                f.source,
                f.occurrence,
                "conditional_branch",
                "branch",
                condition_expr_id="zero",
                true_region_id="yes",
            ),
        ),
    )
    assert WorkloadValueResolver(semantic).evaluate(read, "read").exact == 7


def test_atomic_update_is_not_an_overwriting_assignment():
    f = fixture()
    f.expr("zero", "intimm", literal=0)
    f.expr("seven", "intimm", literal=7)
    f.memory("init", f.region("init"), "write", "zero", "seven")
    f.memory("atomic", f.region("atomic"), "atomic", "zero", "zero")
    read = f.memory("read", f.region("read"), "read", "zero")
    assert WorkloadValueResolver(f.semantic()).evaluate(read, "read").exact is None


def test_truncating_mod_is_not_floor_mod():
    f = fixture()
    f.expr("a", "intimm", literal=-5)
    f.expr("b", "intimm", literal=3)
    f.expr("trunc", "mod", ("a", "b"))
    f.expr("floor", "floormod", ("a", "b"))
    resolver = WorkloadValueResolver(f.semantic())
    assert resolver.evaluate("trunc", "root").exact == -2
    assert resolver.evaluate("floor", "root").exact == 1


def test_public_profile_rejects_conflicting_runtime_metadata_before_cost():
    from unittest.mock import patch
    from tests.test_cache_projection_contracts import _real_gemm_bundle
    from tests.test_source_work_counts import source
    from tilesight_for_tilelang.source_profile import profile_source_primfunc

    raw = source(_real_gemm_bundle())
    external = [
        b
        for b in raw.bundle.semantic.buffers
        if b.scope == "global" and b.role in {"input", "output"}
    ]
    params = tuple(range(len(external)))
    prim = SimpleNamespace(params=params, buffer_map={p: object() for p in params})
    with (
        patch("tilesight_for_tilelang.source_profile.capture_kernel_ir", return_value=SimpleNamespace(
            middle_prim_func=prim,
            device_prim_func=SimpleNamespace(attrs={'target': SimpleNamespace(attrs={'arch': 'sm_90'})}))),
        patch(
            "tilesight_for_tilelang.source_profile.build_source_dag", return_value=raw
        ),
        patch("tilesight_for_tilelang.source_profile.schedule_source_dag") as backend,
    ):
        with pytest.raises(SourceValueError) as error:
            profile_source_primfunc(
                prim,
                kernel_id="bad-metadata",
                model_parameters={},
                runtime_arguments=(
                    {"kind": "tensor", "shape": [999], "dtype": "float64"},
                ),
            )
        assert error.value.code == "SOURCE_INPUT_INVALID"
        backend.assert_not_called()


def test_static_model_projection_preserves_gemm_counts_and_work():
    from tests.test_cache_projection_contracts import _real_gemm_bundle
    from tests.test_source_work_counts import source
    from tilesight_for_tilelang.source_value_analysis import prepare_source_values
    from tilesight_for_tilelang.source_work import project_source_work

    raw = source(_real_gemm_bundle())
    model, _, evidence = prepare_source_values(raw, {})
    assert model.assessment.status == raw.assessment.status
    assert (model.assessment.phase_count, model.assessment.dependency_count) == (
        raw.assessment.phase_count,
        raw.assessment.dependency_count,
    )
    before = project_source_work(raw)
    after = project_source_work(model)
    counts = lambda p: [
        (
            o.operation_id,
            o.work.flops if o.work else None,
            o.work.bytes if o.work else None,
        )
        for o in p.interpreted_operations
    ]
    assert counts(before) == counts(after)
    assert raw.bundle.semantic.expressions == model.bundle.semantic.expressions
    assert evidence.original_digest == raw.assessment.bundle_digest


def test_real_dynamic_loop_missing_then_explicit_values():
    pytest.importorskip("tilelang")
    from tvm import tirx
    from tilesight_for_tilelang.source_dag import build_source_dag
    from tilesight_for_tilelang.source_value_analysis import prepare_source_values
    from tilesight_for_tilelang.source_work import project_source_work

    lengths = tirx.decl_buffer((2,), "int32", name="lengths")
    output = tirx.decl_buffer((64,), "float32", name="output")
    i = tirx.Var("i", "int32")
    loop = tirx.For(
        i,
        0,
        lengths[0],
        tirx.ForKind.SERIAL,
        tirx.BufferStore(output, tirx.const(2.0, "float32"), [i]),
    )
    prim = tirx.PrimFunc(
        [lengths.data, output.data],
        loop,
        buffer_map={lengths.data: lengths, output.data: output},
    )
    raw = build_source_dag(prim, kernel_id="dynamic")
    with pytest.raises(SourceValueError) as err:
        prepare_source_values(raw, {})
    assert err.value.code == "SOURCE_INPUT_REQUIRED"
    model, _, evidence = prepare_source_values(
        raw,
        {},
        {
            "lengths": {"kind": "tensor", "shape": [2], "values": [12, 24]},
        },
    )
    assert model.bundle.semantic.loops[0].trip_count == 12
    assert model.bundle.semantic.axes[0].extent == 12
    assert all(12 in d.shape for d in model.bundle.semantic.domains if d.axis_ids)
    assert raw.bundle.semantic.loops[0].trip_count is None
    assert evidence.resolutions
    work = project_source_work(model, lift_periodic_axes=False)
    assert any(
        o.access.value and o.access.value.write_bytes == 48
        for o in work.interpreted_operations
    )
    assert any(
        o.work and dict(o.work.attrs).get("tl.work.logical_elements") == 12
        for o in work.interpreted_operations
    )


def test_real_dynamic_copy_shares_quantity_between_domain_and_access():
    pytest.importorskip("tilelang")
    import tilelang.language as T
    from tilesight_for_tilelang.source_dag import build_source_dag
    from tilesight_for_tilelang.source_value_analysis import prepare_source_values
    from tilesight_for_tilelang.source_work import project_source_work

    @T.prim_func
    def copying(
        A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), count: T.int32
    ):
        with T.Kernel(1, threads=32):
            T.copy(A[0:count], B[0:count])

    raw = build_source_dag(copying, kernel_id="dynamic-copy")
    model, _, _ = prepare_source_values(raw, {}, {"count": 12})
    operation = next(o for o in model.bundle.semantic.operations if o.kind == "copy")
    domain = next(
        d for d in model.bundle.semantic.domains if d.id == operation.domain_id
    )
    assert 12 in domain.shape
    assert all(
        a.region_shape == (12,)
        for a in model.bundle.semantic.accesses
        if a.id in operation.access_ids
    )
    work = project_source_work(model)
    resolved = next(
        o for o in work.interpreted_operations if o.operation_id == operation.id
    )
    assert resolved.access.value.read_bytes == 48
    assert resolved.access.value.write_bytes == 48


def test_real_uniform_external_branch_needs_input_and_keeps_only_selected_work():
    pytest.importorskip("tilelang")
    from tvm import tirx
    from tilesight_for_tilelang.source_dag import build_source_dag
    from tilesight_for_tilelang.source_value_analysis import prepare_source_values
    from tilesight_for_tilelang.source_semantics import SourceSemanticIndex

    flag = tirx.decl_buffer((1,), "int32", name="flag")
    output = tirx.decl_buffer((2,), "int32", name="output")
    body = tirx.IfThenElse(
        flag[0] > 0, tirx.BufferStore(output, 7, [0]), tirx.BufferStore(output, 9, [1])
    )
    prim = tirx.PrimFunc(
        [flag.data, output.data],
        body,
        buffer_map={flag.data: flag, output.data: output},
    )
    raw = build_source_dag(prim, kernel_id="uniform-branch")
    with pytest.raises(SourceValueError) as error:
        prepare_source_values(raw, {})
    assert error.value.code == "SOURCE_INPUT_REQUIRED"
    model, _, _ = prepare_source_values(
        raw, {}, {"flag": {"kind": "tensor", "shape": [1], "values": [1]}}
    )
    index = SourceSemanticIndex(model.bundle.semantic)
    control = next(
        c for c in model.bundle.semantic.controls if c.kind == "conditional_branch"
    )
    assert index.region_enabled(control.true_region_id, {})
    assert not index.region_enabled(control.false_region_id, {})
