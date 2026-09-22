"""Path records do not silently turn failures into valid model results."""

from dataclasses import FrozenInstanceError, replace

import pytest

from tilesight_for_tilelang.contracts.analysis_path import (
    AnalysisPathAttempt, AnalysisPathSelection, allows_high_ir_fallback,
)
from tilesight_for_tilelang.contracts.codec.json import content_digest


def success(path="middle-ir", wall=1.0):
    return AnalysisPathAttempt(path, "complete", "native", wall_seconds=wall,
                               kernel_body_s=0.001)


def failure(code="MIDDLE_MODULE_UNSUPPORTED", *, status="unsupported", stage="prepare"):
    return AnalysisPathAttempt("middle-ir", status, stage, code, "explanation\nsecond line")


def selected(path="middle-ir", *, attempts=None, requested="auto"):
    return AnalysisPathSelection(requested, path, attempts or (success(path),),
                                 "a" * 64, "b" * 64, (path,), ("assumption",))


def test_middle_success_roundtrip_and_frozen():
    record = selected()
    assert AnalysisPathSelection.from_json(record.canonical()) == record
    with pytest.raises(FrozenInstanceError):
        record.selected_path = "high-ir"


def test_high_fallback_preserves_attempts_and_multiline_reason():
    record = selected("high-ir", attempts=(failure(), success("high-ir")))
    decoded = AnalysisPathSelection.from_payload(record.payload())
    assert decoded == record
    assert decoded.attempts[0].reason == "explanation\nsecond line"


def test_explicit_high_and_both_failed():
    assert selected("high-ir", requested="high-ir").selected_path == "high-ir"
    high_failure = AnalysisPathAttempt("high-ir", "unsupported", "native", "UNCLASSIFIED_FAILURE")
    record = AnalysisPathSelection("auto", None, (failure(), high_failure))
    assert AnalysisPathSelection.from_json(record.canonical()) == record


@pytest.mark.parametrize("code", [
    "SOURCE_INPUT_REQUIRED", "SOURCE_INPUT_INVALID", "CAPTURE_OBJECT_MISMATCH",
    "DEVICE_LAUNCH_ABI_CONFLICT", "COMPILE_CONFIG_INVALID", "CAPACITY_EXCEEDED",
    "CAPTURE_CHECKPOINT_MISSING", "COMPILER_INTERNAL_ERROR", "UNCLASSIFIED_FAILURE",
])
def test_hard_or_unknown_failures_do_not_allow_high(code):
    attempt = failure(code)
    assert not attempt.permits_fallback
    with pytest.raises(ValueError, match="authorize fallback"):
        selected("high-ir", attempts=(attempt, success("high-ir")))


@pytest.mark.parametrize("status", ["error", "timeout"])
def test_even_known_code_cannot_authorize_error_or_timeout(status):
    assert not failure(status=status).permits_fallback


def test_registered_codes_require_matching_producer_stage():
    assert allows_high_ir_fallback("prepare", "MIDDLE_MODULE_UNSUPPORTED")
    assert not allows_high_ir_fallback("native", "MIDDLE_MODULE_UNSUPPORTED")
    assert allows_high_ir_fallback("semantic", "SEMANTIC_CAPABILITY_UNSUPPORTED")
    assert allows_high_ir_fallback("native", "MIDDLE_TRANSFER_PROOF_UNRESOLVED")
    assert not allows_high_ir_fallback("native", "unsupported")


@pytest.mark.parametrize("value", [None, 0, -1, True, float("nan"), float("inf")])
def test_success_requires_finite_positive_native_latency(value):
    with pytest.raises(ValueError):
        replace(success(), kernel_body_s=value)


def test_prepare_complete_is_not_end_to_end_success():
    with pytest.raises(ValueError):
        replace(success(), stage="prepare")
    with pytest.raises(ValueError):
        replace(failure(), kernel_body_s=0.001)


def test_selection_cannot_change_path_after_success():
    with pytest.raises(ValueError):
        selected("high-ir", attempts=(success(), success("high-ir")))
    with pytest.raises(ValueError):
        selected("high-ir", attempts=(failure(), success("high-ir")), requested="middle-ir")
    with pytest.raises(ValueError):
        selected("high-ir")  # auto without first middle attempt
    with pytest.raises(ValueError):
        replace(selected(), selected_path=None)


def test_elapsed_time_changes_audit_not_selected_model_identity():
    first = selected()
    second = replace(first, attempts=(success(wall=55),))
    assert first.audit_digest() != second.audit_digest()
    assert content_digest(first.model_identity()) == content_digest(second.model_identity())
    assert content_digest(first.model_identity()) != content_digest(
        replace(first, selected_analysis_digest="c" * 64).model_identity())


def test_decode_strict_fields_and_duplicate_json_keys():
    payload = selected().payload()
    payload["unexpected"] = 1
    with pytest.raises(ValueError):
        AnalysisPathSelection.from_payload(payload)
    with pytest.raises(ValueError, match="duplicate"):
        AnalysisPathSelection.from_json('{"a": 1, "a": 2}')
    payload = selected().payload()
    payload["attempts"][0]["extra"] = 1
    with pytest.raises(ValueError):
        AnalysisPathSelection.from_payload(payload)
    payload = selected().payload()
    payload["assumptions"] = "not a list"
    with pytest.raises(ValueError):
        AnalysisPathSelection.from_payload(payload)
