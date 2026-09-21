"""Stable workload identity never substitutes for raw artifact integrity."""

from copy import deepcopy

import pytest

from tilesight_tilelang_runtime.contracts import digest
from tilesight_tilelang_runtime.source_identity import (
    IDENTITY_KEYS, V1, V2, identity_view, same_workload, verify_receipt,
)


def receipt_identity_fields(manifest):
    """Historical V2 fixture, not a supported new driver producer."""
    return {"schema_version": "tilesight-runtime-driver-receipt/v2", "source_manifest": manifest,
            "manifest_digest": digest(manifest), "manifest_identity_digest": digest(identity_view(manifest)),
            "source_identity": manifest["source_identity"]}


def manifest():
    identity = {key: str(i) * 64 for i, key in enumerate(IDENTITY_KEYS)}
    return {"schema_version": V2, "source_identity": identity, "stable_source_digest": digest(identity),
            "stable_context_digest": "4" * 64, "entry": {"file": "kernel.py", "input_values": {}},
            "grid": [8, 1, 1], "block": [128, 1, 1], "sm_count": 132,
            "official_revision": "official", "architecture": "H200",
            "source_index": {"phases": [{"id": "capture-phase"}]},
            "process_evidence": {"prim_func_structural_hash": "process-1"}}


def test_three_processes_keep_distinct_integrity_but_same_workload():
    captured = manifest()
    driver, current = deepcopy(captured), deepcopy(captured)
    for i, value in enumerate((driver, current), 2):
        value["process_evidence"]["prim_func_structural_hash"] = f"process-{i}"
        value["source_index"]["phases"][0]["id"] = f"phase-{i}"
    assert len({digest(v) for v in (captured, driver, current)}) == 3
    assert same_workload(captured, current)
    assert identity_view(captured) == identity_view(driver) == identity_view(current)
    receipt = receipt_identity_fields(driver)
    assert receipt["manifest_digest"] != digest(captured)
    verify_receipt(receipt, captured)


@pytest.mark.parametrize("key", IDENTITY_KEYS)
def test_changed_source_or_ir_is_not_repaired_by_rehashing(key):
    captured = manifest()
    driver = deepcopy(captured)
    driver["source_identity"][key] = "f" * 64
    driver["stable_source_digest"] = digest(driver["source_identity"])
    assert not same_workload(captured, driver)
    with pytest.raises(ValueError, match="workload identity"):
        verify_receipt(receipt_identity_fields(driver), captured)


@pytest.mark.parametrize("key,value", [
    ("stable_context_digest", "9" * 64), ("entry", {"file": "kernel.py", "input_values": {"n": 2}}),
    ("grid", [16, 1, 1]), ("block", [256, 1, 1]), ("sm_count", 120),
    ("official_revision", "new-revision"), ("architecture", "other"),
])
def test_changed_execution_context_is_not_repaired_by_rehashing(key, value):
    captured = manifest()
    driver = deepcopy(captured)
    driver[key] = value
    assert not same_workload(captured, driver)
    with pytest.raises(ValueError, match="workload identity"):
        verify_receipt(receipt_identity_fields(driver), captured)


def test_driver_raw_artifact_and_projection_digests_are_both_checked():
    captured = manifest()
    receipt = receipt_identity_fields(deepcopy(captured))
    receipt["source_manifest"]["process_evidence"]["prim_func_structural_hash"] = "changed"
    with pytest.raises(ValueError, match="full manifest digest"):
        verify_receipt(receipt, captured)
    receipt = receipt_identity_fields(deepcopy(captured))
    receipt["manifest_identity_digest"] = "wrong"
    with pytest.raises(ValueError, match="workload identity"):
        verify_receipt(receipt, captured)


def test_v1_strict_receipt_rule_remains_unchanged():
    old = {"schema_version": V1, "source_identity": {"prim_func_structural_hash": "raw"},
           "stable_source_digest": "s", "stable_context_digest": "c"}
    verify_receipt({"manifest_digest": digest(old)}, old)
    with pytest.raises(ValueError, match="matching capture driver receipt"):
        verify_receipt({"manifest_digest": "wrong"}, old)
    assert same_workload(old, deepcopy(old))
    changed = deepcopy(old)
    changed["source_identity"]["prim_func_structural_hash"] = "different"
    assert not same_workload(old, changed)


def test_unknown_versions_missing_fields_and_false_stable_digest_rejected():
    for key in (*IDENTITY_KEYS, "stable_context_digest", "entry"):
        value = manifest()
        (value["source_identity"] if key in IDENTITY_KEYS else value).pop(key)
        with pytest.raises(ValueError):
            identity_view(value)
    for key, new in (("schema_version", "unknown"), ("stable_source_digest", "wrong")):
        value = manifest()
        value[key] = new
        with pytest.raises(ValueError):
            identity_view(value)
    with pytest.raises(ValueError, match="receipt v2"):
        verify_receipt({"manifest_digest": digest(manifest())}, manifest())


def test_joint_report_uses_current_phase_ids_and_keeps_capture_index(tmp_path):
    from tests.test_ncu_runtime_amendment import make_joint, observation
    from tilesight_tilelang_runtime.report import build_report

    obs = observation(tmp_path, {"duration_s": 1e-6})
    joint = make_joint(obs)
    captured = manifest()
    current = deepcopy(captured)
    current["source_index"]["phases"][0]["id"] = "current-phase"
    obs["request"]["source_manifest"] = captured
    obs["request_digest"] = digest(obs["request"])
    joint["source_manifest"] = current
    joint["observed_model_inputs"]["observation_digest"] = digest(obs)
    report = build_report(obs, joint)
    assert report["source_index"] == current["source_index"]
    assert report["capture_source_index"] == captured["source_index"]
    assert report["source_index_scope"] == "current_joint_process"
    current["grid"] = [9, 1, 1]
    report = build_report(obs, joint)
    assert report["source_index_scope"] == "capture_process"
    assert report["comparison"]["joint_relative_difference"] is None
