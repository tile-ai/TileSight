"""Project the actual recalculated joint schedule into a source report envelope."""
from copy import deepcopy

from tilesight_for_tilelang.contracts.results.source import validate_source_report_payload


def joint_source_payload(result):
    if result.get("schema_version") != "tilesight-joint-result/v1":
        raise ValueError("unsupported joint result")
    if result.get("status") in {"not_eligible", "failed"}:
        payload = deepcopy(result["baseline"])
        payload.pop("digest", None)
        payload["report_context"] = {**payload.get("report_context", {}),
            "mode": "model", "requested_mode": "joint",
            "timing_kind": "baseline_model_prediction_joint_unavailable",
            "joint_status": result["status"], "joint_latency_available": False,
            "reason_code": result.get("reason_code"), "reason": result.get("reason"),
            "applied_execution": False, "applied_memory": False,
            "limitations": result.get("limitations", [])}
        return validate_source_report_payload(payload)
    joint = result["joint"]
    native = joint["tilesight_native_latency"]
    periodic = joint['tilesight_periodic']
    # Finite-only requests have no periodic costs (e.g. "not_applicable").
    # Compare identities only when a periodic schedule is actually exported.
    if periodic.get('loops') or periodic.get('source_pipeline'):
        for name in ('operation_cost_digest', 'memory_cost_digest'):
            a, b = native.get(name), periodic.get(name)
            if a is not None and b is not None and a != b:
                raise ValueError('joint periodic/native cost identity mismatch: ' + name)
    key = "periodic_worst_order" if native.get("scenario_results") else "periodic_best_order"
    selected = native.get(key) or {}
    if joint.get("kernel_body_latency_s") != selected.get("kernel_body_s"):
        raise ValueError("joint selected latency disagrees with native result")
    # Copy only source facts from baseline; replace every timing-bearing section.
    payload = deepcopy(result["baseline"])
    payload.update(tilesight_periodic=deepcopy(joint["tilesight_periodic"]),
                   tilesight_native_latency=deepcopy(native), tilesight_composite={},
                   status="complete" if native.get("status") == "complete" else "projection_unsupported")
    payload.pop("digest", None)
    payload["results"] = {"kernel_body_latency": {"selected_order": key,
        "seconds": selected.get("kernel_body_s"), "status": native.get("status")}}
    payload.setdefault("report_facts", {})["memory_cost"] = deepcopy(joint.get("memory_cost"))
    # Older joint documents retained this process-local index in the manifest.
    # It belongs to this exact baseline/joint run, not another compilation.
    index = result.get('source_manifest', {}).get('source_index', {})
    for name in ('operations', 'phases', 'dependencies', 'buffers'):
        if name not in payload['report_facts'] and name in index:
            payload['report_facts'][name] = deepcopy(index[name])
    payload["report_facts"]["execution"] = deepcopy(joint.get("execution", {}))
    payload["report_context"] = {**payload.get("report_context", {}),
        "mode": "joint", "timing_kind": "model_prediction_after_observation_feedback",
        "not_measured_phase_timing": True, "selection": deepcopy(result.get("selection", [])),
        "applied_execution": result.get("applied_execution"), "applied_memory": result.get("applied_memory"),
        "baseline_kernel_body_s": result["baseline"].get("results", {}).get("kernel_body_latency", {}).get("seconds"),
        "limitations": result.get("limitations", [])}
    return validate_source_report_payload(payload)
