"""Pure V4 contracts: one owner, strict identity, no preparation during decode."""
from copy import deepcopy
from dataclasses import FrozenInstanceError
from pathlib import Path
import subprocess
import sys

import pytest

from tilesight_for_tilelang.contracts import content_digest as digest, canonical_json
from tilesight_for_tilelang.contracts.analysis import AnalysisRequest
from tilesight_for_tilelang.contracts.runtime.source import V4, COMPILED_IDENTITY_KEYS, RuntimeRecord
from tilesight_for_tilelang.contracts.codec.source_manifest import (
    compiled_driver_options, decode_source_manifest, encode_source_manifest, identity_view, effective_bound_inputs,
    receipt_identity_fields, same_workload, validate_runtime_record, verify_receipt,
)


def manifest_v4():
    request = AnalysisRequest.from_entry(dict(file="kernel.py", function="build", factory_args={"n": 16}))
    config = dict(target={"kind": "cuda", "arch": "sm_90a"}, target_host={"kind": "c"}, opt_level=3,
                  pass_configs={}, compile_flags=[], compiler={"build": "fixture"},
                  capture_schema="kernel-ir-capture/v1", environment={})
    identity = {key: digest(key) for key in COMPILED_IDENTITY_KEYS}
    identity.update(factory_args_hash=digest(request.data["factory_args"]),
                    specialization_hash=digest(request.data["specialization"]),
                    compile_identity_sha256=digest(config))
    bound = dict(parameters={"n": 16}, buffer_shapes={}, input_values={},
                 external_bindings=[{"identity": ["shape", 0, 0], "dtype": "int32", "value": 16}],
                 binding_aliases={"parameters": {"n": ["shape", 0, 0]}, "input_values": {}})
    return dict(schema_version=V4, analysis_request=request.payload(), source_identity=identity,
        stable_source_digest=digest(identity), bound_inputs=bound, stable_context_digest=digest(effective_bound_inputs(bound)),
        compile_identity=config, grid=[1,1,1], block=[128,1,1], sm_count=132, device_kernel="main_kernel",
        source_selection=dict(function="build", prim_func_name="main", kernel_id="build",
                              source_launch_id="launch:main", device_kernel="main_kernel"),
        execution_facts=dict(dynamic_shared_bytes=0, selected_shared_bytes=0, status="partial", allocations=[],
            mechanisms=[], cluster=[1,1,1], field_sources=[["launch", "compiler_device_ir", "matched"],
                ["shared", "compiler_device_ir", "no allocation"], ["mechanisms", "middle_ir_estimate", "no positive evidence"]]),
        official_revision="preview", architecture="H200_SXM.microbench", source_index={"phases": []},
        provenance={"compiler_option_sources": {"target": ["builder"]}}, process_evidence={},
        identity_scope="strict fixture")


def observation_v4(manifest):
    receipt = {**receipt_identity_fields(manifest), "runtime_compile_options": compiled_driver_options(manifest),
               "runtime_compiler_identity": manifest["compile_identity"]["compiler"],
               "device_uuid": "GPU-fixture", "warmup": 1, "target_calls": 1}
    request = dict(schema_version="tilesight-ncu-request/v2", source_manifest=manifest,
                   target={"symbol": manifest["device_kernel"]}, device={"uuid": "GPU-fixture"}, capture={"warmup": 1})
    return dict(schema_version="tilesight-ncu-observation/v2", request=request, request_digest=digest(request),
                provenance={"driver_receipt": receipt})


def test_request_is_immutable_and_defaults_have_one_canonical_owner():
    raw = dict(file="kernel.py", function="build", factory_args={"nested": [1,2]})
    request = AnalysisRequest.from_entry(raw)
    raw["factory_args"]["nested"][0] = 99
    assert request.payload()["factory_args"]["nested"] == [1,2]
    with pytest.raises(TypeError):
        request.data["factory_args"]["nested"][0] = 3
    with pytest.raises(FrozenInstanceError):
        request.data = {}
    equivalent = AnalysisRequest.from_entry({**request.file_kwargs(), "progress": object(), "tilesight_source_root": "elsewhere"})
    assert request.canonical() == equivalent.canonical()
    with pytest.raises(ValueError, match="unknown"):
        AnalysisRequest.from_entry({**raw, "unregistered_input": 1})


def test_v4_rejects_new_path_request_even_when_explicitly_middle():
    from tilesight_for_tilelang.contracts.analysis import ANALYSIS_REQUEST_SCHEMA_V2
    manifest = manifest_v4()
    manifest["analysis_request"].update(schema_version=ANALYSIS_REQUEST_SCHEMA_V2, analysis_path="middle-ir")
    with pytest.raises(ValueError, match="original v1"):
        identity_view(manifest)


def test_codec_roundtrip_is_data_only_and_all_public_identity_exports_are_aliases():
    from tilesight_tilelang_runtime import source_identity as compatibility
    record = decode_source_manifest(canonical_json(manifest_v4()))
    assert encode_source_manifest(record) == manifest_v4()
    assert compatibility.identity_view is identity_view
    assert not hasattr(record, "source_dag") and not hasattr(record, "capture")


def test_effective_identity_ignores_declaration_and_presentation_not_effective_fields():
    first = manifest_v4()
    second = deepcopy(first)
    second["analysis_request"]["scalar_parameters"] = {"n": 16}
    second["analysis_request"]["target"] = {"kind": "cuda", "arch": "sm_90a"}
    second["provenance"] = {"compiler_option_sources": {"target": ["request"]}, "binding_sources": {"n": "scalar_parameters"}}
    second["source_index"] = {"phases": [{"id": "another-process"}]}
    assert digest(first) != digest(second)
    assert same_workload(first, second)
    verify_receipt(receipt_identity_fields(second), first)


@pytest.mark.parametrize("field,value", [("grid", [2,1,1]), ("block", [64,1,1]), ("sm_count", 120),
    ("official_revision", "different"), ("architecture", "different")])
def test_effective_launch_model_changes_always_change_workload(field, value):
    first = manifest_v4()
    second = deepcopy(first)
    second[field] = value
    assert not same_workload(first, second)


def test_ir_input_config_and_fallback_changes_are_not_repaired_by_rehashing():
    first = manifest_v4()
    for field in ("device_ir_sha256", "middle_ir_sha256", "source_ir_sha256", "host_ir_sha256", "normalized_ir_sha256"):
        second = deepcopy(first)
        second["source_identity"][field] = "f"*64
        second["stable_source_digest"] = digest(second["source_identity"])
        assert not same_workload(first, second)
    second = deepcopy(first)
    second["bound_inputs"]["parameters"]["n"] = 32
    second["bound_inputs"]["external_bindings"][0]["value"] = 32
    second["stable_context_digest"] = digest(effective_bound_inputs(second["bound_inputs"]))
    assert not same_workload(first, second)
    second = deepcopy(first)
    second["compile_identity"]["compile_flags"] = ["-O0"]
    second["source_identity"]["compile_identity_sha256"] = digest(second["compile_identity"])
    second["stable_source_digest"] = digest(second["source_identity"])
    assert not same_workload(first, second)
    second = deepcopy(first)
    second["execution_facts"]["field_sources"][2][2] = "another fallback reason"
    assert not same_workload(first, second)


@pytest.mark.parametrize("mutate", [
    lambda v: v.update(unregistered=1), lambda v: v.pop("bound_inputs"),
    lambda v: v.update(grid=[True,1,1]), lambda v: v.update(stable_context_digest="0"*64),
    lambda v: v["analysis_request"]["factory_args"].update(n=20),
    lambda v: v["source_selection"].update(kernel_id="another"),
    lambda v: v["compile_identity"].update(option_sources={}),
    lambda v: v["execution_facts"]["field_sources"].pop(),
    lambda v: v["analysis_request"]["scalar_parameters"].update(n=999),
    lambda v: v["analysis_request"]["input_values"].update(A={"kind": "uniform_tensor", "value": 1}),
])
def test_missing_unknown_conflicting_fields_fail_decode(mutate):
    value = manifest_v4()
    mutate(value)
    with pytest.raises(ValueError):
        decode_source_manifest(value)


def test_raw_json_rejects_duplicate_keys_and_nonfinite_values():
    for text in ('{"schema_version": "a", "schema_version": "b"}', '{"x": NaN}', '{"x": 1e999}'):
        with pytest.raises(ValueError):
            decode_source_manifest(text)


def test_full_artifact_integrity_remains_distinct_from_workload_identity():
    captured = manifest_v4()
    receipt = receipt_identity_fields(deepcopy(captured))
    receipt["source_manifest"]["provenance"]["note"] = "changed after sealing"
    with pytest.raises(ValueError, match="full manifest digest"):
        verify_receipt(receipt, captured)


def test_runtime_record_checks_actual_compiler_and_launch_without_model():
    manifest = manifest_v4()
    observation = observation_v4(manifest)
    record = RuntimeRecord(decode_source_manifest(manifest), observation)
    assert validate_runtime_record(record) is record
    observation["provenance"]["driver_receipt"]["runtime_compile_options"]["compile_flags"] = ["-O0"]
    with pytest.raises(ValueError, match="actual driver compiler options"):
        validate_runtime_record(RuntimeRecord(decode_source_manifest(manifest), observation))


def test_legacy_joint_is_rejected_before_preparation(monkeypatch):
    from tilesight_tilelang_runtime import joint
    monkeypatch.setattr(joint, "load_profile", lambda *a: pytest.fail("legacy reached model"))
    for version in ("v1", "v2", "v3"):
        with pytest.raises(ValueError, match="legacy"):
            joint.run_joint({"request": {"source_manifest": {"schema_version": "tilesight-runtime-source-manifest/" + version}}}, {})


def test_legacy_records_cannot_produce_new_receipts_or_model_inputs():
    from tests.test_runtime_source_identity import manifest as legacy_manifest
    old = legacy_manifest()
    with pytest.raises(ValueError, match="report-only"):
        receipt_identity_fields(old)
    with pytest.raises(ValueError, match="report-only"):
        validate_runtime_record(RuntimeRecord(decode_source_manifest(old), {}))


@pytest.mark.parametrize("field", ["warmup", "target_calls"])
def test_runtime_protocol_does_not_confuse_boolean_with_integer(field):
    manifest = manifest_v4()
    observation = observation_v4(manifest)
    observation["provenance"]["driver_receipt"][field] = True
    with pytest.raises(ValueError, match="launch protocol"):
        validate_runtime_record(RuntimeRecord(decode_source_manifest(manifest), observation))


def test_actual_compiler_option_identity_is_type_sensitive():
    manifest = manifest_v4()
    manifest["compile_identity"]["pass_configs"] = {"tl.flag": True}
    manifest["source_identity"]["compile_identity_sha256"] = digest(manifest["compile_identity"])
    manifest["stable_source_digest"] = digest(manifest["source_identity"])
    observation = observation_v4(manifest)
    observation["provenance"]["driver_receipt"]["runtime_compile_options"] = {
        **compiled_driver_options(manifest), "pass_configs": {"tl.flag": 1}}
    with pytest.raises(ValueError, match="actual driver compiler options"):
        validate_runtime_record(RuntimeRecord(decode_source_manifest(manifest), observation))


def test_cold_contract_runtime_imports_do_not_load_model_or_compilers():
    root = Path(__file__).resolve().parents[1]
    code = """
import sys
sys.path[:0] = sys.argv[1:]
from tilesight_for_tilelang.contracts.analysis import AnalysisRequest
from tilesight_for_tilelang.contracts.codec.source_manifest import decode_source_manifest
from tilesight_tilelang_runtime import source_identity, cli, report
assert source_identity.identity_view.__module__ == 'tilesight_for_tilelang.contracts.codec.source_manifest'
blocked = ('tilesight_for_tilelang.model', 'tilelang', 'tvm', 'torch', 'tilesight')
assert not [n for n in sys.modules if any(n == p or n.startswith(p+'.') for p in blocked)]
"""
    result = subprocess.run([sys.executable, "-I", "-c", code, str(root/"src"), str(root/"runtime/src")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
