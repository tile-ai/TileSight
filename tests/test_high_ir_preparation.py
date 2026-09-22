"""Restored source intent and shared inputs; no public fallback policy here."""
from dataclasses import replace
import importlib.util
import inspect
from types import SimpleNamespace as NS

import pytest

from tilesight_for_tilelang.contracts.source.high_ir import HighIRSourceEvidence
from tilesight_for_tilelang.model.frontend.high_ir import prepare_high_ir_source, validate_high_ir_source
from tilesight_for_tilelang.model.frontend.source_snapshot import snapshot_source_ir
from tilesight_for_tilelang.model.input_preparation import prepare_source_inputs, model_json_parameters


def evidence():
    return HighIRSourceEvidence("1" * 64, "2" * 64, "sm_90a", "request")


def assert_same_bundle_semantics(left, right):
    from tilesight_for_tilelang.contracts import canonical_json
    import json
    def differences(a, b, path=""):
        if isinstance(a, dict) and isinstance(b, dict):
            # Existing node-local structural_hash includes free Var identity.
            # The isolated copy therefore has different stable_id labels, not
            # different occurrence ids, binding edges, work or dependencies.
            return [x for key in a.keys() | b.keys()
                    if key not in {"stable_id", "facts_digest"}
                    for x in differences(a.get(key), b.get(key), path + "." + key)]
        if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            return [x for i, (av, bv) in enumerate(zip(a, b))
                    for x in differences(av, bv, path + f"[{i}]")]
        return [] if a == b else [(path, str(a)[:150], str(b)[:150])]
    diff = differences(json.loads(canonical_json(left)), json.loads(canonical_json(right)))
    assert not diff, diff[:12]


@pytest.mark.parametrize("changes", [{"source_sha256": "bad"}, {"source_json_sha256": "x" * 64},
                                     {"target_arch": ""}, {"target_origin": "gpu"}])
def test_evidence_rejects_invalid_identity(changes):
    with pytest.raises(ValueError):
        replace(evidence(), **changes)


def test_input_binding_is_the_existing_block_not_a_second_policy():
    # Mechanical extraction gate. The public API owner will replace this source
    # block with the helper; the real equivalence tests below remain authoritative.
    from tilesight_for_tilelang.model import api
    old = inspect.getsource(api.prepare_source_primfunc)
    if "    original_source = source" not in old:
        pytest.skip("public API has already adopted the shared helper")
    old = old[old.index("    original_source = source"):old.index("    selection, environment = select_device_execution")]
    new = inspect.getsource(prepare_source_inputs)
    new = new[new.index("    original_source = source"):new.index("    return PreparedSourceInputs")]
    assert old.replace("_model_json_parameters", "model_json_parameters") == new


def test_nested_input_normalization_preserves_values():
    from types import MappingProxyType
    assert model_json_parameters({"n": MappingProxyType({"shape": (2,), "values": (3, 4)})}) == {
        "n": {"shape": [2], "values": [3, 4]}}


def test_high_source_transfer_is_not_middle_or_compiler_evidence():
    from tests.test_transfer_modeling import tma_fixture
    from tilesight_for_tilelang.model.graph.transfer_requests import resolve_transfer_modeling
    from tilesight_for_tilelang.contracts.source.transfer_modeling import TransferModelingPlan
    source = tma_fixture().source_dag()
    source.source_evidence = evidence()
    plan = resolve_transfer_modeling(source)
    assert plan.active and all(s.basis == "high_level_ir_assumption" for s in plan.selections)
    assert plan.wait_publication_policy is None
    assert TransferModelingPlan.from_payload(plan.payload()) == plan


def test_high_source_feedback_and_deleted_provenance_are_rejected():
    from tests.test_transfer_modeling import tma_fixture
    from tilesight_for_tilelang.model.frontend.device_execution import register_prepared_environment, validate_device_execution
    source = tma_fixture().source_dag()
    source.source_evidence = evidence()
    source.snapshot = object()
    source.bundle.device_execution = None
    source.bundle.execution_selection = None
    register_prepared_environment(source, {}, {})
    assert validate_device_execution(source) is None
    with pytest.raises(ValueError, match="RUNTIME_ASSOCIATION_UNPROVED"):
        validate_device_execution(NS(**{**vars(source), "observed_inputs": object()}))
    with pytest.raises(ValueError, match="verified same-process preparation"):
        validate_device_execution(NS(**{**vars(source), "source_evidence": None}))


real = pytest.mark.skipif(importlib.util.find_spec("tilelang") is None, reason="real high IR requires TileLang")


@pytest.fixture
def forbid_compilation(monkeypatch):
    import tilelang
    from tilesight_for_tilelang.model.frontend import capture
    lower = importlib.import_module("tilelang.engine.lower")
    def forbidden(*args, **kwargs):
        pytest.fail("high IR preparation must not capture, lower or compile")
    monkeypatch.setattr(capture, "capture_kernel_ir", forbidden)
    monkeypatch.setattr(lower, "lower_to_host_device_ir", forbidden)
    monkeypatch.setattr(tilelang, "compile", forbidden)


@real
def test_snapshot_is_independent_and_high_prepare_is_no_lowering(forbid_compilation):
    from tilelang import tvm
    from tests.test_device_execution_context import simple_prim
    prim = simple_prim()
    module = tvm.IRModule({"source": prim}).with_attr("source_marker", 7)
    snap = snapshot_source_ir(prim, ir_module=module)
    assert not snap.source_module.same_as(module)
    assert not snap.source_prim_func.same_as(prim)
    module.update_func(module.get_global_var("source"), prim.with_attr("changed_native", 1))
    snap.verify()
    source = prepare_high_ir_source(snap, kernel_id="copy")
    assert source.assessment.status == "complete"
    values = prepare_source_inputs(source, snap.source_prim_func, model_parameters={})
    validate_high_ir_source(values.source_dag, snap)
    assert values.source_dag.quantity_context == values.value_analysis
    with pytest.raises(ValueError, match="source evidence"):
        validate_high_ir_source(replace(source, source_evidence=None), snap)
    snap.source_module.update_func(snap.source_module.get_global_var("source"),
                                   snap.source_prim_func.with_attr("changed_evidence", 1))
    with pytest.raises(ValueError, match="raw high-level source snapshot"):
        snap.verify()


@real
def test_source_target_and_module_conflicts(forbid_compilation):
    from tilelang import tvm
    from tests.test_device_execution_context import simple_prim
    prim = simple_prim()
    with pytest.raises(ValueError, match="MODEL_TARGET_CONFLICT"):
        snapshot_source_ir(prim, target={"kind": "cuda", "arch": "sm_90a"},
                           builder=NS(target={"kind": "cuda", "arch": "sm_80"}))
    with pytest.raises(ValueError, match="MODEL_TARGET_UNSUPPORTED"):
        snapshot_source_ir(prim, target={"kind": "llvm"})
    with pytest.raises(ValueError, match="CAPTURE_MODULE_UNSUPPORTED"):
        snapshot_source_ir(prim, ir_module=tvm.IRModule({"a": prim, "b": prim}))
    with pytest.raises(ValueError, match="CAPTURE_MODULE_ROOT_CONFLICT"):
        snapshot_source_ir(prim, ir_module=tvm.IRModule({"a": prim.with_attr("not_same", 1)}))


@real
def test_shared_inputs_equal_existing_public_binding(monkeypatch):
    from tests.fixtures.manifest_scalar_kernel import build_scalar
    from tilesight_for_tilelang.model import api
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle
    prim = build_scalar()
    capture = NS(middle_prim_func=prim, compile_identity_json='{"target":{"arch":"sm_90a"}}')
    monkeypatch.setattr(api, "capture_kernel_ir", lambda *a, **k: capture)
    monkeypatch.setattr(api, "select_device_execution", lambda *a, **k: (None, None))
    monkeypatch.setattr(api, "_bind_prepared_request", lambda prepared, request: prepared)
    options = dict(model_parameters={"alpha": 3, "factory_only": 9}, construction_parameters=True,
                   scalar_parameters={"alpha": 3})
    old = api.prepare_source_primfunc(prim, kernel_id="scalar", **options)
    source = build_source_dag(prim, kernel_id="scalar", target_arch="sm_90a", specialization={})
    new = prepare_source_inputs(source, prim, **options)
    for name in ("parameters", "buffer_shapes", "input_values", "binding_sources", "binding_context", "value_analysis"):
        assert getattr(new, name) == getattr(old, name), name
    assert encode_analysis_plan_bundle(new.source_dag.bundle) == encode_analysis_plan_bundle(old.source_dag.bundle)
    assert new.parameters == {"alpha": 3}


@real
def test_value_dependent_work_consumes_explicit_input(forbid_compilation):
    from tilelang import tvm
    from tilesight_for_tilelang.model.values.resolver import SourceValueError
    tir = tvm.tirx
    lengths = tir.decl_buffer((2,), "int32", name="lengths")
    out = tir.decl_buffer((64,), "float32", name="out")
    i = tir.Var("i", "int32")
    prim = tir.PrimFunc([lengths.data, out.data],
        tir.For(i, 0, lengths[0], tir.ForKind.SERIAL,
                tir.BufferStore(out, tir.const(2., "float32"), [i])),
        buffer_map={lengths.data: lengths, out.data: out})
    snap = snapshot_source_ir(prim)
    source = prepare_high_ir_source(snap, kernel_id="values")
    with pytest.raises(SourceValueError) as error:
        prepare_source_inputs(source, snap.source_prim_func, model_parameters={})
    assert error.value.code == "SOURCE_INPUT_REQUIRED"
    prepared = prepare_source_inputs(source, snap.source_prim_func, model_parameters={}, input_values={
        "lengths": {"kind": "tensor", "shape": [2], "values": [12, 24]}})
    assert prepared.source_dag.bundle.semantic.loops[0].trip_count == 12
    validate_high_ir_source(prepared.source_dag, snap)


@real
def test_layout_snapshot_preserves_extracted_semantics_without_lowering(forbid_compilation):
    from pathlib import Path
    import json
    from tilesight_for_tilelang.contracts.core import KernelEntry
    from tilesight_for_tilelang.model.frontend.entry import resolve_kernel_entry
    from tilesight_for_tilelang.model.analysis import build_source_dag
    from tilesight_for_tilelang.model.work.source import project_source_work
    root = Path(__file__).resolve().parents[1] / "examples"
    factory = json.loads((root / "configs/gemm-h200-8192-shape.json").read_text())
    schedule = json.loads((root / "configs/gemm-h200-8192-schedule.json").read_text())
    resolved = resolve_kernel_entry(KernelEntry(file=str(root / "kernels/gemm.py"),
        function="build_kernel", factory_args=factory, specialization=schedule))
    snap = snapshot_source_ir(resolved.prim_func, builder=resolved.builder,
                               ir_module=resolved.ir_module)
    assert "Layout" in snap.source_json
    original = build_source_dag(resolved.prim_func, kernel_id="layout", target_arch=snap.target_arch,
                                specialization=schedule)
    cloned = prepare_high_ir_source(snap, kernel_id="layout", specialization=schedule)
    assert_same_bundle_semantics(original.bundle, cloned.bundle)
    projected = []
    for item, prim in ((original, resolved.prim_func), (cloned, snap.source_prim_func)):
        inputs = prepare_source_inputs(item, prim, model_parameters=factory, construction_parameters=True)
        projected.append(project_source_work(inputs.source_dag, parameter_bindings=inputs.parameters,
                                             buffer_shape_overrides=inputs.buffer_shapes))
    assert projected[0] == projected[1]
    snap.verify()


@real
def test_snapshot_keeps_same_name_axes_and_definitions_distinct(forbid_compilation):
    from tilelang import tvm
    from tilesight_for_tilelang.model.analysis import build_source_dag
    tir = tvm.tirx
    outer, inner, value = (tir.Var("i", "int32"), tir.Var("i", "int32"), tir.Var("v", "int32"))
    out = tir.decl_buffer((6,), "int32", name="out")
    body = tir.For(outer, 0, 2, tir.ForKind.SERIAL,
        tir.For(inner, 0, 3, tir.ForKind.SERIAL,
            tir.SeqStmt([tir.Bind(value, outer * 3 + inner), tir.BufferStore(out, value, [value])])))
    prim = tir.PrimFunc([out.data], body, buffer_map={out.data: out})
    snap = snapshot_source_ir(prim)
    original = build_source_dag(prim, kernel_id="same_names", target_arch=snap.target_arch, specialization={})
    cloned = prepare_high_ir_source(snap, kernel_id="same_names")
    assert_same_bundle_semantics(original.bundle, cloned.bundle)
    assert len(cloned.bundle.semantic.loops) == 2
    identities = {e.source.details.get("bound_axis_fact_id")
                  for e in cloned.bundle.semantic.expressions if e.source is not None}
    assert len(identities - {None}) == 2
