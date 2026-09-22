"""Real CPU lowering contracts for the official paired-IR entry."""

from dataclasses import replace
import json
import importlib.util
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("tilelang") is None, reason="real CPU lowering requires TileLang")


def replace_device(capture, device):
    """Binder fault injection only; this modified capture cannot verify."""
    from tilelang import tvm
    functions = dict(capture.device_module.functions)
    functions[capture.device_module.get_global_var(capture.device_selection.device_global)] = device
    return replace(capture, device_module=tvm.IRModule(functions))


def simple_prim():
    pytest.importorskip("tilelang")
    import tilelang.language as T
    @T.prim_func
    def copy(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            for i in T.Parallel(128):
                B[i] = A[i] + 1
    return copy


def test_real_capture_and_prepare_roundtrip():
    from tilesight_for_tilelang.model.api import prepare_source_primfunc
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle, decode_analysis_plan_bundle
    prepared = prepare_source_primfunc(simple_prim(), kernel_id="copy", model_parameters={}, target={"kind": "cuda", "arch": "sm_90a"})
    context = prepared.source_dag.bundle.device_execution
    assert context.grid == (1,1,1) and context.block == (128,1,1)
    assert context.dynamic_shared_bytes == 0 and not context.allocations
    assert dict(prepared.capture.artifact_hashes).keys() == {"source", "middle", "normalized", "host", "device"}
    assert decode_analysis_plan_bundle(encode_analysis_plan_bundle(prepared.source_dag.bundle)).device_execution == context
    assert prepared.value_analysis.model_digest == prepared.source_dag.assessment.bundle_digest


def test_real_prepared_external_identity_not_descriptor_label_or_channel():
    from tilesight_for_tilelang.model.api import prepare_source_file
    from tilesight_tilelang_runtime.joint import prepare_manifest
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.contracts.codec.source_manifest import same_workload
    entry = dict(file=str(Path(__file__).parent / "fixtures" / "manifest_scalar_kernel.py"),
        function="build_scalar", factory_args={"alpha": 3, "factory_only": 9},
        target={"kind": "cuda", "arch": "sm_90a"})
    descriptor = {"kind": "scalar", "parameter_index": 2, "dtype": "int32", "value": 3}
    entries = [entry, {**entry, "scalar_parameters": {"alpha": 3}},
               {**entry, "input_values": {"label_a": descriptor}},
               {**entry, "input_values": {"label_b": descriptor}},
               {**entry, "input_values": {"alpha": 3}}]
    prepared = [prepare_source_file(**item) for item in entries]
    assert all(p.parameters == {"alpha": 3} for p in prepared)
    manifests = [prepare_manifest(item, prepared=p) for item, p in zip(entries, prepared)]
    assert all(same_workload(manifests[0], manifest) for manifest in manifests)
    assert len({content_digest(m) for m in manifests}) == 5
    with pytest.raises(ValueError, match="entry request differs"):
        prepare_manifest(entries[1], prepared=prepared[0])
    for value in (1.5, "three", 2**40):
        with pytest.raises((ValueError, RuntimeError), match="scalar|integer|external parameter"):
            prepare_source_file(**{**entry, "scalar_parameters": {"alpha": value}})


def test_explicit_target_required():
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
    with pytest.raises(ValueError, match="COMPILE_TARGET_REQUIRED"):
        capture_kernel_ir(simple_prim())


def test_compiler_config_conflict():
    from types import SimpleNamespace
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
    with pytest.raises(ValueError, match="COMPILE_CONFIG_CONFLICT"):
        capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"},
                          builder=SimpleNamespace(pass_configs={"tl.disable_warp_specialized": True}),
                          pass_configs={"tl.disable_warp_specialized": False})


@pytest.fixture(scope="module")
def prepared_copy():
    from tilesight_for_tilelang.model.api import prepare_source_primfunc
    return prepare_source_primfunc(simple_prim(), kernel_id="copy", model_parameters={},
                                  target={"kind": "cuda", "arch": "sm_90a"})


def test_primfunc_config_and_flags_are_effective():
    from tilesight_for_tilelang.model.frontend.capture import compile_identity
    prim = simple_prim().with_attr("tilelang_pass_configs", {"tl.disable_warp_specialized": True})
    prim = prim.with_attr("tilelang_compile_flags", ["-DA=1"])
    config, _, _ = compile_identity(prim, target={"kind": "cuda", "arch": "sm_90a"}, compile_flags=["-DB=1"])
    assert config["pass_configs"]["tl.disable_warp_specialized"]
    assert config["compile_flags"] == config["pass_configs"]["tl.device_compile_flags"] == ["-DA=1", "-DB=1"]
    with pytest.raises(ValueError, match="COMPILE_CONFIG_CONFLICT"):
        compile_identity(prim, target={"kind": "cuda", "arch": "sm_90a"}, pass_configs={"tl.disable_warp_specialized": False})
    from tilelang.transform import PassConfigKey
    from types import SimpleNamespace
    config, _, _ = compile_identity(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"},
        builder=SimpleNamespace(pass_configs={PassConfigKey.TL_ENABLE_FAST_MATH: True}))
    assert config["pass_configs"]["tl.enable_fast_math"] is True
    config, _, _ = compile_identity(prim, target={"kind": "cuda", "arch": "sm_90a"},
        pass_configs={"tl.device_compile_flags": ["-DPASS=1"]}, compile_flags=["-DB=1"])
    assert config["compile_flags"] == config["pass_configs"]["tl.device_compile_flags"] == ["-DPASS=1", "-DA=1", "-DB=1"]


def test_embedded_target_host_conflict():
    from types import SimpleNamespace
    from tilesight_for_tilelang.model.frontend.capture import compile_identity
    with pytest.raises(ValueError, match="target_host sources disagree"):
        compile_identity(simple_prim(), target={"kind": "cuda", "arch": "sm_90a", "host": {"kind": "c"}},
            builder=SimpleNamespace(target={"kind": "cuda", "arch": "sm_90a", "host": {"kind": "llvm"}}))
    target = {"kind": "cuda", "arch": "sm_90a", "host": {"kind": "c"}}
    with pytest.raises(ValueError, match="target_host sources disagree"):
        compile_identity(simple_prim(), target=target, target_host={"kind": "llvm"})
    assert compile_identity(simple_prim(), target=target, target_host={"kind": "c"})[0]["target_host"]["kind"] == "c"


def test_runtime_helper_applies_three_flag_sources_once(monkeypatch):
    import tilelang
    from types import SimpleNamespace
    from tilesight_for_tilelang.model.frontend.capture import compile_identity
    from tools.capture.source_driver_contract import compile_captured_source
    prim = simple_prim().with_attr("tilelang_compile_flags", ["-DIR=1"])
    config, _, _ = compile_identity(prim, target={"kind": "cuda", "arch": "sm_90a"},
        pass_configs={"tl.device_compile_flags": ["-DPASS=1"]}, compile_flags=["-DEXTERNAL=1"])
    options = {k: config[k] for k in ("target", "target_host", "pass_configs", "compile_flags")}
    monkeypatch.setattr("tilesight_tilelang_runtime.source_identity.compiled_driver_options", lambda manifest: options)
    calls = []
    def compile(actual, **kwargs):
        calls.append(1)
        assert "tilelang_compile_flags" not in actual.attrs
        assert "tl.device_compile_flags" not in kwargs["pass_configs"]
        assert kwargs["compile_flags"] == ["-DPASS=1", "-DIR=1", "-DEXTERNAL=1"]
        return SimpleNamespace(pass_configs=kwargs["pass_configs"], compile_flags=kwargs["compile_flags"])
    monkeypatch.setattr(tilelang, "compile", compile)
    compile_captured_source(prim, {})
    assert calls == [1]
    assert "tilelang_compile_flags" in prim.attrs


@pytest.mark.parametrize("level", [0, 1, 2, 4])
def test_runtime_opt_level_contract(level):
    from tilesight_for_tilelang.model.frontend.capture import compile_identity
    with pytest.raises(ValueError, match="opt_level=3"):
        compile_identity(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"}, opt_level=level)


def test_prepared_input_semantic_and_capture_mismatch(prepared_copy):
    from tilesight_for_tilelang.model.api import validate_prepared_source
    prepared = prepared_copy
    validate_prepared_source(prepared)
    for field, value in (("input_values", {"A": {"kind": "uniform_tensor", "value": 3}}),
                         ("binding_sources", {"forged": "scalar_parameters"}), ("request", None)):
        with pytest.raises(ValueError, match="verified preparation"):
            validate_prepared_source(replace(prepared, **{field: value}))
    with pytest.raises(ValueError, match="verified preparation"):
        validate_prepared_source(replace(prepared, value_analysis=replace(prepared.value_analysis,
            inputs=({"external_identity": ["parameter", 0], "value": 7},))))
    with pytest.raises(ValueError, match="input mismatch"):
        validate_prepared_source(replace(prepared, parameters={"changed": 1}))
    semantic = prepared.source_dag.bundle.semantic
    changed = replace(semantic, launch=replace(semantic.launch, block=(64, 1, 1)))
    source = replace(prepared.source_dag, bundle=replace(prepared.source_dag.bundle, semantic=changed))
    with pytest.raises(ValueError, match="semantic mismatch"):
        validate_prepared_source(replace(prepared, source_dag=source))
    capture = replace(prepared.capture, artifacts=tuple((n, v + " ") for n, v in prepared.capture.artifacts))
    with pytest.raises(ValueError, match="capture and execution context"):
        validate_prepared_source(replace(prepared, capture=capture))
    capture = replace(prepared.capture, source_prim_func=shared_prim())
    with pytest.raises(ValueError, match="CAPTURE_OBJECT_MISMATCH"):
        validate_prepared_source(replace(prepared, capture=capture))
    context = replace(prepared.source_dag.bundle.device_execution, block=(64,1,1))
    source = replace(prepared.source_dag, bundle=replace(prepared.source_dag.bundle, device_execution=context))
    with pytest.raises(ValueError, match="execution fields differ"):
        validate_prepared_source(replace(prepared, source_dag=source))
    from types import SimpleNamespace
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_grid import source_launch_residency
    with pytest.raises(ValueError, match="verified same-process"):
        source_launch_residency(source, SimpleNamespace(configurable_smem_capacity=228*1024), {}, {}, {})
    from tilesight_for_tilelang.model.backends.tilesight.native import model_source_native_latency
    from tilesight_for_tilelang.model.backends.tilesight.periodic import schedule_source_dag
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_costs import bind_official_pipeline_costs
    for consumer in (model_source_native_latency, schedule_source_dag, lambda source: bind_official_pipeline_costs(source, None)):
        with pytest.raises(ValueError, match="verified same-process"):
            consumer(source)


def test_wgmma_absence_is_partial_middle_selection(prepared_copy):
    context = prepared_copy.source_dag.bundle.device_execution
    assert context.status == "partial"
    assert context.field_source("launch")[0] == "compiler_device_ir"
    assert context.field_source("shared")[0] == "compiler_device_ir"
    assert context.field_source("mechanisms")[0] == "middle_ir_estimate"
    assert not context.mechanisms


def test_construction_config_is_not_an_internal_axis_assignment(prepared_copy):
    from tilesight_for_tilelang.model.api import prepare_source_primfunc
    axis = prepared_copy.source_dag.bundle.semantic.axes[0].name
    kwargs = dict(kernel_id="copy", model_parameters={axis: 9}, target={"kind": "cuda", "arch": "sm_90a"})
    with pytest.raises(ValueError, match="cannot bind internal"):
        prepare_source_primfunc(simple_prim(), **kwargs)
    prepared = prepare_source_primfunc(simple_prim(), construction_parameters=True, **kwargs)
    assert prepared.model_parameters[axis] == 9
    assert axis not in prepared.parameters
    assert prepared.source_dag.bundle.device_execution.block == (128, 1, 1)


def test_missing_redundant_extent_metadata_uses_host(prepared_copy):
    from tilesight_for_tilelang.model.frontend.device_execution import bind_device_execution
    capture = prepared_copy.capture
    capture = replace_device(capture, capture.device_prim_func.without_attr("thread_extent"))
    context = bind_device_execution(capture, prepared_copy.source_dag, {}, {})
    assert context.block == (128, 1, 1)
    assert context.field_source("launch")[0] == "compiler_device_ir"


def test_launch_fallback_preserves_known_device_threads(prepared_copy, monkeypatch):
    from tilesight_for_tilelang.model.frontend.device_execution import bind_device_execution, HostInputs
    from tilesight_for_tilelang.model.frontend.capture import CaptureError
    capture = prepared_copy.capture
    original = HostInputs.integer
    # Simulate an unsupported host reader for one grid dimension only.
    def integer(self, node, active=()):
        if str(node) == "1":
            raise CaptureError("HOST_VALUE_UNRESOLVED", "test symbolic grid reader")
        return original(self, node, active)
    monkeypatch.setattr(HostInputs, "integer", integer)
    source = prepared_copy.source_dag
    logical = replace(source.bundle.semantic.launch, block=(32, 1, 1))
    source = replace(source, bundle=replace(source.bundle, device_execution=None, execution_selection=None,
                                          semantic=replace(source.bundle.semantic, launch=logical)))
    context = bind_device_execution(capture, source, {}, {})
    assert context.block == (128, 1, 1)
    assert context.field_source("launch")[0] == "middle_ir_estimate"
    assert json.loads(context.launch_binding_json)["dimension_sources"]["threadIdx.x"] == "compiler_device_ir"


def test_thread_conflict_is_not_fallback(prepared_copy):
    from tilelang import tvm
    from tilesight_for_tilelang.model.frontend.device_execution import bind_device_execution
    capture = prepared_copy.capture
    extents = dict(capture.device_prim_func.attrs["thread_extent"])
    extents["threadIdx.x"] = tvm.tirx.IntImm("int32", 64)
    capture = replace_device(capture, capture.device_prim_func.with_attr("thread_extent", extents))
    with pytest.raises((ValueError, RuntimeError), match="DEVICE_THREAD_CONFLICT"):
        bind_device_execution(capture, prepared_copy.source_dag, {}, {})


def test_multifunction_module_is_explicitly_rejected():
    from tilelang import tvm
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
    prim = simple_prim()
    with pytest.raises(ValueError, match="CAPTURE_MODULE_UNSUPPORTED"):
        capture_kernel_ir(prim, ir_module=tvm.IRModule({"main": prim, "other": prim}),
                          target={"kind": "cuda", "arch": "sm_90a"})
    with pytest.raises(ValueError, match="CAPTURE_MODULE_ROOT_CONFLICT"):
        capture_kernel_ir(prim, ir_module=tvm.IRModule({"main": shared_prim()}),
                          target={"kind": "cuda", "arch": "sm_90a"})


@pytest.mark.parametrize("changed", [{"target": {"kind": "cuda", "arch": "sm_90"}},
    {"input_values": {"A": {"kind": "uniform_tensor", "value": 2}}},
    {"specialization": {"N": 3}}, {"compile_flags": ["-DNEW=1"]}, {"function": "other"}])
def test_manifest_rejects_changed_request(prepared_copy, changed):
    from tilesight_for_tilelang.model.api import normalize_analysis_request
    from tilesight_tilelang_runtime.joint import prepare_manifest
    entry = {"file": str(Path(__file__).resolve()), "function": "simple_prim", "factory_args": {},
             "target": {"kind": "cuda", "arch": "sm_90a"}}
    from tilesight_for_tilelang.model.preparation import _bind_prepared_request
    prepared = _bind_prepared_request(prepared_copy, normalize_analysis_request(entry))
    with pytest.raises(ValueError, match="entry request differs"):
        prepare_manifest({**entry, **changed}, prepared=prepared)


def shared_prim():
    pytest.importorskip("tilelang")
    import tilelang.language as T
    @T.prim_func
    def copy(A: T.Tensor((128,), "float32"), B: T.Tensor((128,), "float32")):
        with T.Kernel(1, threads=128):
            shared = T.alloc_shared((128,), "float32")
            T.copy(A, shared)
            T.copy(shared, B)
    return copy


def test_shared_pool_and_whole_group_fallback():
    from tilelang import tvm
    from tilesight_for_tilelang.model.api import prepare_source_primfunc
    from tilesight_for_tilelang.model.frontend.device_execution import bind_device_execution
    prepared = prepare_source_primfunc(shared_prim(), kernel_id="shared", model_parameters={},
                                      target={"kind": "cuda", "arch": "sm_90a"})
    context = prepared.source_dag.bundle.device_execution
    assert context.dynamic_shared_bytes == 512
    assert len(context.allocations) == 1
    device = prepared.capture.device_prim_func
    missing = replace_device(prepared.capture, device.without_attr("dyn_shared_memory_buf"))
    assert bind_device_execution(missing, prepared.source_dag, {}, {}).dynamic_shared_bytes == 512
    conflicting = replace_device(prepared.capture, device.with_attr("dyn_shared_memory_buf", tvm.tirx.IntImm("int32", 256)))
    with pytest.raises(ValueError, match="DEVICE_SHARED_CONFLICT"):
        bind_device_execution(conflicting, prepared.source_dag, {}, {})
    conditional = tvm.tirx.IfThenElse(tvm.tirx.IntImm("bool", 1), device.body, None)
    capture = replace_device(prepared.capture, device.with_body(conditional))
    partial = bind_device_execution(capture, prepared.source_dag, {}, {})
    assert partial.dynamic_shared_bytes == 512
    assert partial.declared_shared_bytes is None
    assert partial.selected_shared_bytes == 512  # not pool + middle shared = 1024
    assert partial.field_source("shared")[0] == "middle_ir_estimate"


def test_formal_file_manifest_uses_exact_prepared_once(monkeypatch):
    from tilesight_for_tilelang.model.api import prepare_source_file
    from tilesight_tilelang_runtime.joint import prepare_manifest
    from tilesight_tilelang_runtime.source_identity import compiled_driver_options, verify_compiled_driver
    entry = {"file": str(Path(__file__).resolve()), "function": "simple_prim", "factory_args": {},
             "target": {"kind": "cuda", "arch": "sm_90a"}}
    prepared = prepare_source_file(**entry)
    def forbidden(*args, **kwargs):
        raise AssertionError("manifest tried to capture/prepare twice")
    monkeypatch.setattr("tilesight_for_tilelang.model.api.prepare_source_file", forbidden)
    manifest = prepare_manifest(entry, prepared=prepared)
    receipt = {"runtime_compile_options": compiled_driver_options(manifest),
               "runtime_compiler_identity": manifest["compile_identity"]["compiler"]}
    verify_compiled_driver(manifest, receipt)
    with pytest.raises(ValueError, match="compiler options differ"):
        verify_compiled_driver(manifest, {**receipt, "runtime_compile_options": {}})
    with pytest.raises(ValueError, match="compiler build differs"):
        verify_compiled_driver(manifest, {**receipt, "runtime_compiler_identity": {}})
    with pytest.raises(ValueError, match="JSON input metadata"):
        prepare_manifest({**entry, "runtime_arguments": (1,)}, prepared=prepared)
    with pytest.raises(ValueError, match="JSON input metadata"):
        prepare_manifest(entry, prepared=replace(prepared, has_live_runtime_arguments=True))


def test_late_lowering_failure_never_builds_old_source(monkeypatch):
    import importlib
    from tilesight_for_tilelang.model import api
    lower_module = importlib.import_module("tilelang.engine.lower")
    original = lower_module.lower_to_host_device_ir
    calls = []
    def late_failure(*args, **kwargs):
        calls.append(1)
        original(*args, **kwargs)
        raise RuntimeError("intentional failure after middle checkpoint")
    monkeypatch.setattr(lower_module, "lower_to_host_device_ir", late_failure)
    original_build = api.build_source_dag
    built = []
    def build_middle(prim, **kwargs):
        built.append(prim)
        return original_build(prim, **kwargs)
    monkeypatch.setattr(api, "build_source_dag", build_middle)
    prepared = api.prepare_source_primfunc(simple_prim(), kernel_id="copy", model_parameters={},
                                         target={"kind": "cuda", "arch": "sm_90a"})
    assert calls == [1]
    assert len(built) == 1 and built[0].same_as(prepared.capture.middle_prim_func)
    assert prepared.capture.lowering_failure_json is not None
    assert prepared.source_dag.bundle.device_execution is None


def test_v3_synthetic_observation_selects_capacity_without_double_margin(monkeypatch):
    """Contract fixture only: this is not a collected runtime observation."""
    from types import SimpleNamespace
    from tilesight_for_tilelang.model.api import prepare_source_file
    from tilesight_tilelang_runtime.joint import prepare_manifest
    from tilesight_tilelang_runtime.source_identity import receipt_identity_fields, compiled_driver_options
    from tilesight_tilelang_runtime.contracts import digest
    from tilesight_tilelang_runtime.associate import select_inputs
    from tilesight_for_tilelang.contracts import content_digest
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle
    from tilesight_for_tilelang.model.graph.synchronization import periodic_source_context_digest
    from tilesight_for_tilelang.model.backends.tilesight.source_pipeline_grid import source_launch_residency
    entry = {"file": str(Path(__file__).resolve()), "function": "simple_prim", "factory_args": {},
             "target": {"kind": "cuda", "arch": "sm_90a"}}
    prepared = prepare_source_file(**entry)
    manifest = prepare_manifest(entry, prepared=prepared)
    receipt = {**receipt_identity_fields(manifest), "device_uuid": "GPU-fixture", "device_name": "H200 fixture",
               "warmup": 1, "target_calls": 1, "runtime_compile_options": compiled_driver_options(manifest),
               "runtime_compiler_identity": manifest["compile_identity"]["compiler"]}
    request = {"schema_version": "tilesight-ncu-request/v2", "source_manifest": manifest,
               "target": {"symbol": manifest["device_kernel"], "name_base": "function", "launch_skip": 0},
               "device": {"uuid": "GPU-fixture"}, "command": ["synthetic-test-only"],
               "capture": {"cache_control": "none", "clock_control": "none", "replay_mode": "application",
                           "warmup": 1, "profile_from_start": "off"}}
    metrics = {"sm_count": 132, "smem_dynamic": 0, "smem_static": 512, "smem_allocated": 512,
               "registers_per_thread_allocated": 32, "cta_limit_blocks": 32, "cta_limit_registers": 4,
               "cta_limit_shared_mem": 16, "cta_limit_warps": 16}
    for prefix, dimensions in (("grid", manifest["grid"]), ("block", manifest["block"]), ("cluster", [1,1,1])):
        metrics.update({prefix + "_" + axis: n for axis, n in zip("xyz", dimensions)})
    observation = {"schema_version": "tilesight-ncu-observation/v2", "status": "partial", "synthetic": True,
                   "request": request, "request_digest": digest(request), "provenance": {"driver_receipt": receipt},
                   "metrics": {k: {"status": "supported", "value": v, "category": "A"} for k, v in metrics.items()}}
    source = prepared.source_dag
    options = dict(model_source_digest=content_digest(encode_analysis_plan_bundle(source.bundle)),
                   model_context_digest=periodic_source_context_digest(source, prepared.parameters, prepared.buffer_shapes, {}))
    inputs, _ = select_inputs(observation, manifest, **options)
    arch = SimpleNamespace(configurable_smem_capacity=228*1024, sm_count=132)
    selected = source_launch_residency(replace(source, observed_inputs=inputs), arch, prepared.parameters, {}, prepared.buffer_shapes)[3]
    assert selected["environment_source"] == "runtime_observation"
    assert selected["model_shared_margin_bytes"] == 0
    assert selected["modeled_shared_capacity_bytes"] == 512
    assert selected["selected_ctas_per_sm"] == 4
    import os
    if os.environ.get("TILESIGHT_SOURCE_ROOT"):
        from tilesight_for_tilelang.model.api import profile_prepared_source
        from tilesight_tilelang_runtime import joint
        profile = profile_prepared_source(prepared)
        calls = []
        def load(supplied):
            assert supplied == entry
            calls.append(1)
            return profile
        monkeypatch.setattr(joint, "load_profile", load)
        monkeypatch.setattr("tilesight_for_tilelang.model.api.prepare_source_file",
                            lambda **kw: pytest.fail("joint repeated preparation"))
        result = joint.run_joint(observation, entry)
        assert calls == [1]
        assert result["applied_execution"]
        assert result["joint"]["execution"]["model_shared_margin_bytes"] == 0
    observation["metrics"]["smem_dynamic"]["value"] = 128
    with pytest.raises(ValueError, match="dynamic shared launch differs"):
        select_inputs(observation, manifest, **options)
