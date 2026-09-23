"""Numerical differences are not acquisition comparability or accuracy claims."""

import math

from .associate import metric
from .source_identity import same_workload


def environment_comparison(observation, reference=None, *, nominal_sm_hz=None):
    receipt = observation.get("provenance", {}).get("driver_receipt", {})
    actual = {"device_name": receipt.get("device_name"), "sm_count": metric(observation, "sm_count"),
              "sm_frequency_hz": metric(observation, "sm_frequency_hz"),
              "source_identity": observation["request"].get("source_manifest", {}).get("source_identity")}
    actual.update({"capture." + k: observation["request"]["capture"].get(k) for k in ("cache_control", "clock_control", "replay_mode", "warmup", "profile_from_start")})
    if reference is not None and (not isinstance(reference, dict) or not isinstance(reference.get("source"), str) or not reference["source"].strip()):
        raise ValueError("comparison reference requires an explicit provenance source")
    reference = reference or {}
    tolerance = reference.get("frequency_tolerance_pct", 1.0)
    accuracy_tolerance = reference.get("relative_difference_tolerance")
    for value in (tolerance, accuracy_tolerance):
        if value is not None and (type(value) not in {int, float} or not math.isfinite(value) or value < 0):
            raise ValueError("invalid comparison tolerance")
    expected = {**reference, **{"capture." + k: v for k, v in reference.get("capture", {}).items()}}
    fields = []
    for key, value in actual.items():
        target = expected.get(key)
        missing = value is None or target is None
        if key == "sm_frequency_hz":
            missing = missing or type(target) not in {int, float} or target <= 0 or value == 0
        matched = not missing and (abs(value / target - 1) * 100 <= tolerance if key == "sm_frequency_hz" else value == target)
        fields.append({"field": key, "observed": value, "reference": target, "status": "unknown" if missing else "matched" if matched else "mismatched"})
    status = "mismatched" if any(f["status"] == "mismatched" for f in fields) else "matched" if all(f["status"] == "matched" for f in fields) else "unknown"
    return {"status": status, "eligible": status == "matched", "fields": fields,
            "reasons": [f["field"] + ": " + f["status"] for f in fields if f["status"] != "matched"],
            "reference_source": reference.get("source"), "reference": reference or None,
            "frequency_tolerance_pct": tolerance, "relative_difference_tolerance": accuracy_tolerance,
            "nominal_sm_hz": nominal_sm_hz, "nominal_frequency_role": "official configuration only; not an exact measured calibration reference",
            "policy": "explicit reference metadata match; no official cost scaling; numerical differences do not require environment match"}


def numerical_comparison(observation, joint):
    captured = observation["request"].get("source_manifest", {})
    modeled = joint.get("source_manifest", {})
    same_source = same_workload(captured, modeled)
    latency = joint["baseline"]["results"]["kernel_body_latency"]
    measured_scope = {name: obj.get("timing_scope", "kernel_body") for name, obj in (
        ("observation", observation), ("request", observation["request"]), ("metric", observation.get("metrics", {}).get("duration_s", {})))}
    model_scope = {name: obj.get("timing_scope", "kernel_body") for name, obj in (("result", joint), ("joint", joint["joint"]), ("baseline", latency))}
    same_scope = all(s == "kernel_body" for s in (*measured_scope.values(), *model_scope.values()))
    measured = metric(observation, "duration_s")
    baseline = latency["seconds"]
    predicted = joint["joint"]["kernel_body_latency_s"]
    reasons = []
    if not same_source:
        reasons.append("source/workload identity is missing or differs")
    if not same_scope:
        reasons.append("timing scopes differ or are not kernel_body")
    if measured is None or measured <= 0:
        reasons.append("NCU duration is missing or nonpositive")
    def difference(value):
        return (value - measured) / measured if not reasons and type(value) in {int, float} and math.isfinite(value) and value >= 0 else None
    environment = joint.get("comparison_eligibility") or environment_comparison(observation)
    if environment.get("status") not in {"matched", "mismatched", "unknown"}:
        environment = environment_comparison(observation, nominal_sm_hz=environment.get("nominal_sm_hz"))
    relative = difference(predicted)
    limit = environment.get("relative_difference_tolerance")
    verdict = "not_assessed"
    if environment.get("status") == "matched" and limit is not None and relative is not None:
        verdict = "within_explicit_tolerance" if abs(relative) <= limit else "outside_explicit_tolerance"
    return {"baseline_s": baseline, "joint_s": predicted, "ncu_duration_s": measured,
            "baseline_relative_difference": difference(baseline), "joint_relative_difference": relative,
            "formula": "(model_seconds - observed_seconds) / observed_seconds",
            "numerical_eligibility": {"eligible": not reasons, "reasons": reasons, "same_source": same_source, "same_scope": same_scope},
            "scope": {"model": model_scope, "observed": measured_scope, "legacy_default": "v2 registered duration_s and native kernel_body field mean single GPU kernel body"},
            "environment": environment, "accuracy_assessment": verdict, "is_calibration": False,
            "interpretation": "Signed numerical differences under the observed conditions do not imply that an accuracy target was met; environment matching and accuracy thresholds are assessed separately."}
