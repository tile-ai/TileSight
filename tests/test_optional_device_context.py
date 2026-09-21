"""Optional device evidence never substitutes for a middle launch proof."""
from dataclasses import replace
import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("tilelang") is None, reason="requires real CPU TileLang")


@pytest.fixture
def captured():
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
    return capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"})


def test_complete_modules_and_position_selection_roundtrip(captured):
    captured.verify()
    assert captured.device_selection is not None
    assert captured.host_module is not None and captured.device_module is not None
    assert captured.payload()["schema_version"] == "kernel-ir-capture/v2"


def test_device_module_mutation_and_deleted_selection_do_not_verify(captured):
    from tilelang import tvm
    changed = tvm.IRModule({**dict(captured.device_module.functions),
        tvm.ir.GlobalVar("unused"): captured.device_prim_func.with_attr("global_symbol", "unused")})
    with pytest.raises(ValueError, match="CAPTURE_OBJECT_MISMATCH"):
        replace(captured, device_module=changed).verify()
    with pytest.raises(ValueError, match="CAPTURE_OBJECT_MISMATCH"):
        replace(captured, device_selection=None).verify()
    from tests.test_device_execution_context import shared_prim
    changed_source = shared_prim()
    snapshots = dict(captured.object_snapshots)
    snapshots["source_prim_func"] = tvm.ir.save_json(changed_source)
    with pytest.raises(ValueError, match="source module root"):
        replace(captured, source_prim_func=changed_source, object_snapshots=tuple(snapshots.items())).verify()
    changed_middle = captured.middle_prim_func.with_body(tvm.tirx.Evaluate(0))
    snapshots = dict(captured.object_snapshots)
    snapshots["normalized"] = tvm.ir.save_json(changed_middle)
    artifacts = dict(captured.artifacts)
    artifacts["normalized"] = tvm.ir.save_json(tvm.IRModule({"main": changed_middle}))
    with pytest.raises(ValueError, match="raw middle root"):
        replace(captured, middle_prim_func=changed_middle, object_snapshots=tuple(snapshots.items()),
                artifacts=tuple(artifacts.items())).verify()


@pytest.fixture
def extra_device_lowering(monkeypatch):
    from tilelang import tvm
    import importlib
    lower = importlib.import_module("tilelang.engine.lower")
    original = lower.lower_to_host_device_ir
    def extra(*args, **kwargs):
        host, device, params, target, target_host = original(*args, **kwargs)
        func = next(iter(device.functions.values()))
        device = tvm.IRModule({**dict(device.functions), tvm.ir.GlobalVar("unused"): func.with_attr("global_symbol", "unused")})
        return host, device, params, target, target_host
    monkeypatch.setattr(lower, "lower_to_host_device_ir", extra)


def test_extra_device_definition_preserves_capture_but_is_not_selected(extra_device_lowering):
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
    capture = capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"})
    assert capture.device_selection is None and capture.device_prim_func is None
    assert len(capture.device_module.functions) == 2
    capture.verify()


def test_shared_middle_region_object_at_two_positions_is_two_launches(captured):
    from tilelang import tvm
    from tilesight_for_tilelang.model.frontend.capture_selection import middle_launch_path
    tir = tvm.tirx
    axis = tir.IterVar(tvm.ir.Range.from_min_extent(0, 1), tir.Var("bx", "int32"), tir.IterVar.ThreadIndex, "blockIdx.x")
    region = tir.AttrStmt(axis, "thread_extent", 1, tir.Evaluate(0))
    prim = tir.PrimFunc([], region)
    assert middle_launch_path(prim) == "body"
    with pytest.raises(ValueError, match="found 2"):
        middle_launch_path(prim.with_body(tir.SeqStmt([region, region])))
    wrapped = tir.For(tir.Var("i", "int32"), 0, 2, tir.ForKind.SERIAL, region)
    with pytest.raises(ValueError, match="MIDDLE_LAUNCH_CONTROL_UNSUPPORTED"):
        middle_launch_path(prim.with_body(wrapped))
    outside_call = tir.SeqStmt([tir.Bind(tir.Var("host_value", "int32"), tir.call_extern("int32", "side_effect")), region])
    with pytest.raises(ValueError, match="MIDDLE_OUTSIDE_EXECUTION_UNSUPPORTED"):
        middle_launch_path(prim.with_body(outside_call))


def test_repeated_host_call_object_is_not_unique(captured):
    from tilelang import tvm
    from tilesight_for_tilelang.model.frontend.capture_selection import optional_device_selection
    tir = tvm.tirx
    statement = tir.Evaluate(captured.host_launch)
    host = captured.host_prim_func.with_body(tir.SeqStmt([statement, statement]))
    module = tvm.IRModule({captured.device_selection.host_global: host})
    selection, reason = optional_device_selection(module, captured.device_module)
    assert selection is None and "found 2" in reason


def test_optional_prepared_model_and_runtime_boundary(extra_device_lowering):
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.api import prepare_source_primfunc, profile_prepared_source
    from tilesight_for_tilelang.model.preparation import validate_prepared_source, require_runtime_eligibility
    from tilesight_for_tilelang.model.frontend.device_execution import validate_device_execution
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle, decode_analysis_plan_bundle
    prepared = prepare_source_primfunc(simple_prim(), kernel_id="optional", model_parameters={},
        target={"kind": "cuda", "arch": "sm_90a"})
    source = prepared.source_dag
    assert source.bundle.device_execution is None
    assert source.bundle.execution_selection.status == "not_applied"
    assert source.bundle.execution_selection.reason_code == "DEVICE_KERNEL_AMBIGUOUS"
    validate_prepared_source(prepared)
    assert validate_device_execution(source, {}, {}, {}) is None
    decoded = decode_analysis_plan_bundle(encode_analysis_plan_bundle(source.bundle))
    assert decoded.execution_selection == source.bundle.execution_selection
    assert decoded.device_execution is None
    profile = profile_prepared_source(prepared)
    assert profile.native.status == "complete", profile.native.reason
    assert profile.payload()["compiled_execution"]["device_execution"] is None
    with pytest.raises(ValueError, match="RUNTIME_ASSOCIATION_UNPROVED"):
        require_runtime_eligibility(prepared)
    stripped = replace(source, bundle=replace(source.bundle, execution_selection=None))
    with pytest.raises(ValueError, match="verified same-process"):
        validate_device_execution(stripped)
    with pytest.raises(ValueError, match="RUNTIME_ASSOCIATION_UNPROVED"):
        validate_device_execution(replace(source, observed_inputs=object()))
    with pytest.raises(ValueError, match="input mismatch"):
        validate_prepared_source(replace(prepared, parameters={"other": 1}))


def test_relation_unknown_and_proven_conflict_are_distinct():
    from tilelang import tvm
    from tilesight_for_tilelang.model.frontend.device_execution import _require_equal
    analyzer = tvm.arith.Analyzer()
    one, two = tvm.tirx.IntImm("int32", 1), tvm.tirx.IntImm("int32", 2)
    _require_equal(analyzer, one, one, "KNOWN_CONFLICT", "equal")
    with pytest.raises(ValueError, match="KNOWN_CONFLICT"):
        _require_equal(analyzer, one, two, "KNOWN_CONFLICT", "unequal")
    with pytest.raises(ValueError, match="DEVICE_RELATION_UNPROVED"):
        _require_equal(analyzer, tvm.tirx.Var("x", "int32"), one, "KNOWN_CONFLICT", "unknown")


@pytest.mark.parametrize("form", ["loop", "conditional", "unknown_call"])
def test_final_host_control_or_unknown_call_disables_only_device(monkeypatch, form):
    import importlib
    from tilelang import tvm
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.api import prepare_source_primfunc, profile_prepared_source
    from tilesight_for_tilelang.model.preparation import require_runtime_eligibility
    lower = importlib.import_module("tilelang.engine.lower")
    original = lower.lower_to_host_device_ir
    def modified(*args, **kwargs):
        host, device, params, target, target_host = original(*args, **kwargs)
        key, func = next(iter(host.functions.items()))
        tir = tvm.tirx
        if form == "loop":
            body = tir.For(tir.Var("i", "int32"), 0, 2, tir.ForKind.SERIAL, func.body)
        elif form == "conditional":
            body = tir.IfThenElse(tir.Var("condition", "bool"), func.body, None)
        else:
            body = tir.SeqStmt([func.body, tir.Evaluate(tir.call_extern("int32", "unknown_launch"))])
        return tvm.IRModule({key: func.with_body(body)}), device, params, target, target_host
    monkeypatch.setattr(lower, "lower_to_host_device_ir", modified)
    prepared = prepare_source_primfunc(simple_prim(), kernel_id="host_control", model_parameters={},
        target={"kind": "cuda", "arch": "sm_90a"})
    assert prepared.source_dag.bundle.device_execution is None
    expected = "HOST_CALL_FORM_UNSUPPORTED" if form == "unknown_call" else "HOST_LAUNCH_CONTROL_UNSUPPORTED"
    assert prepared.source_dag.bundle.execution_selection.reason_code == expected
    assert profile_prepared_source(prepared).native.status == "complete"
    with pytest.raises(ValueError, match="RUNTIME_ASSOCIATION_UNPROVED"):
        require_runtime_eligibility(prepared)


def test_lowering_failure_retains_available_capture_but_never_falls_back(monkeypatch):
    import importlib
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
    lower = importlib.import_module("tilelang.engine.lower")
    def fail(*args, **kwargs):
        raise RuntimeError("lowering failed deliberately")
    monkeypatch.setattr(lower, "lower_to_host_device_ir", fail)
    with pytest.raises(RuntimeError, match="lowering failed deliberately") as result:
        capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"})
    assert set(dict(result.value.artifacts)) == {"source"}
