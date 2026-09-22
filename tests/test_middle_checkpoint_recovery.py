"""A usable middle checkpoint does not require successful later compilation."""
from dataclasses import replace
import importlib.util

import pytest


def partial_selection():
    from tilesight_for_tilelang.contracts.schema.execution import KernelExecutionSelection
    return KernelExecutionSelection(
        "kernel-execution-selection/v2", "kernel", "launch", "body", "not_applied",
        "LOWERING_AFTER_MIDDLE_FAILED", "compiler failed after middle", "null",
        '{"capture_schema":"kernel-ir-capture/v3"}',
        tuple((name, "a" * 64) for name in ("source", "middle", "normalized", "lowering_failure")),
        "b" * 64, "c" * 64)


def test_partial_selection_has_explicit_distinct_contract():
    from tilesight_for_tilelang.contracts.schema.execution import KernelExecutionSelection
    row = partial_selection()
    assert row.status == "not_applied"
    # Test the canonical dataclass directly without inventing a fake full bundle.
    from dataclasses import asdict
    assert KernelExecutionSelection(**asdict(row)) == row
    for changes in (
        {"schema_version": "kernel-execution-selection/v1"},
        {"status": "adopted", "device_selection_json": '{"symbol":"invented"}'},
        {"reason_code": "DEVICE_KERNEL_AMBIGUOUS"},
        {"compile_identity_json": '{"capture_schema":"kernel-ir-capture/v2"}'},
        {"artifact_hashes": row.artifact_hashes[:-1]},
    ):
        with pytest.raises(ValueError):
            replace(row, **changes)


requires_tilelang = pytest.mark.skipif(importlib.util.find_spec("tilelang") is None,
                                     reason="requires real CPU TileLang")


@pytest.fixture
def late_failure(monkeypatch):
    import tilelang
    from tilelang import tvm

    @tvm.tirx.transform.prim_func_pass(opt_level=0, name="tl.LowerTileOp")
    def fail_after_middle(func, mod, ctx):
        raise RuntimeError("deliberate failure inside LowerTileOp")

    monkeypatch.setattr(tilelang.transform, "LowerTileOp", lambda: fail_after_middle)


@requires_tilelang
def test_late_failure_retains_middle_and_never_fabricates_device(late_failure):
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.api import prepare_source_primfunc, profile_prepared_source
    from tilesight_for_tilelang.model.preparation import require_runtime_eligibility
    from tilesight_for_tilelang.model.codec import encode_analysis_plan_bundle, decode_analysis_plan_bundle
    prepared = prepare_source_primfunc(simple_prim(), kernel_id="middle_only", model_parameters={},
                                     target={"kind": "cuda", "arch": "sm_90a"})
    capture = prepared.capture
    capture.verify()
    assert capture.middle_prim_func is not None
    assert capture.host_module is None and capture.device_module is None
    assert capture.device_selection is None
    assert set(dict(capture.artifacts)) == {"source", "middle", "normalized", "lowering_failure"}
    payload = capture.payload()
    assert payload["schema_version"] == "kernel-ir-capture/v3"
    assert payload["lowering_status"] == "failed_after_middle"
    assert payload["lowering_failure"]["pass_name"] == "tl.LowerTileOp"
    assert "deliberate failure" in payload["lowering_failure"]["reason"]
    selection = prepared.source_dag.bundle.execution_selection
    assert selection.status == "not_applied"
    assert selection.reason_code == "LOWERING_AFTER_MIDDLE_FAILED"
    assert prepared.source_dag.bundle.device_execution is None
    bundle = prepared.source_dag.bundle
    assert decode_analysis_plan_bundle(encode_analysis_plan_bundle(bundle)).execution_selection == selection
    profile = profile_prepared_source(prepared)
    assert profile.native.status == "complete", profile.native.reason
    assert profile.payload()["compiled_execution"]["capture"]["lowering_status"] == "failed_after_middle"
    with pytest.raises(ValueError, match="RUNTIME_ASSOCIATION_UNPROVED"):
        require_runtime_eligibility(prepared)


@requires_tilelang
def test_partial_capture_cannot_drop_failure_or_invent_final_artifacts(late_failure):
    from tilelang import tvm
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir
    capture = capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"})
    for changed in (
        replace(capture, lowering_failure_json=None),
        replace(capture, host_module=tvm.IRModule({})),
        replace(capture, selection_diagnostic_json='{}'),
        replace(capture, lowering_failure_json='{}'),
        replace(capture, artifacts=tuple((name, text) for name, text in capture.artifacts if name != "lowering_failure")),
    ):
        with pytest.raises(ValueError, match="CAPTURE_OBJECT_MISMATCH"):
            changed.verify()


@requires_tilelang
def test_middle_scope_validation_is_not_bypassed(late_failure, monkeypatch):
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir, CaptureError
    from tilesight_for_tilelang.model.frontend import capture_selection

    def reject(prim):
        raise CaptureError("MIDDLE_LAUNCH_SCOPE_UNSUPPORTED", "multiple middle regions")

    monkeypatch.setattr(capture_selection, "middle_launch_path", reject)
    with pytest.raises(CaptureError, match="MIDDLE_LAUNCH_SCOPE_UNSUPPORTED"):
        capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"})


@requires_tilelang
def test_capture_integrity_error_is_not_optional(monkeypatch):
    import tilelang
    from tilelang import tvm
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir, CaptureError

    @tvm.tirx.transform.prim_func_pass(opt_level=0, name="tl.LowerTileOp")
    def corrupt(func, mod, ctx):
        raise CaptureError("CAPTURE_CHECKPOINT_AMBIGUOUS", "bad observer")

    monkeypatch.setattr(tilelang.transform, "LowerTileOp", lambda: corrupt)
    with pytest.raises(CaptureError, match="CAPTURE_CHECKPOINT_AMBIGUOUS"):
        capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"})


@requires_tilelang
def test_swallowed_capture_error_still_rejects_and_context_is_restored(monkeypatch):
    import importlib
    from tests.test_device_execution_context import simple_prim
    from tilesight_for_tilelang.model.frontend.capture import capture_kernel_ir, CaptureError, _ACTIVE_CAPTURE_ERRORS
    lower = importlib.import_module("tilelang.engine.lower")
    original = lower.lower_to_host_device_ir

    def swallowed(*args, **kwargs):
        result = original(*args, **kwargs)
        try:
            raise CaptureError("CAPTURE_OBJECT_MISMATCH", "swallowed integrity failure")
        except CaptureError:
            pass
        return result

    monkeypatch.setattr(lower, "lower_to_host_device_ir", swallowed)
    with pytest.raises(CaptureError, match="swallowed integrity failure"):
        capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"})
    assert _ACTIVE_CAPTURE_ERRORS.get() is None
    monkeypatch.setattr(lower, "lower_to_host_device_ir", original)
    capture = capture_kernel_ir(simple_prim(), target={"kind": "cuda", "arch": "sm_90a"})
    assert capture.lowering_failure_json is None
    capture.verify()
