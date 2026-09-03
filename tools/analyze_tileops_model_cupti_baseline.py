"""Join frozen model and CUPTI artifacts and classify validation discrepancies.

This tool is intentionally diagnostic-only.  Its issue codes describe observed
error shapes and reviewable hypotheses; they do not alter prediction results.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median
from typing import Any

if __package__:
    from tools.tileops_cupti_validation import (
        canonical_call_arguments,
        canonical_semantic_entry_identity,
        file_sha256,
        stable_json_digest,
        validate_measurement_evidence_identity,
        validate_prediction_identity,
        validate_stable_workload_identity,
    )
else:
    from tileops_cupti_validation import (
        canonical_call_arguments,
        canonical_semantic_entry_identity,
        file_sha256,
        stable_json_digest,
        validate_measurement_evidence_identity,
        validate_prediction_identity,
        validate_stable_workload_identity,
    )


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return value


def _request(observation: dict[str, Any], request_id: str) -> dict[str, Any] | None:
    performance = observation.get("model_performance")
    if not isinstance(performance, dict):
        raise TypeError("profile observation has no model_performance")
    reports = performance.get("request_reports")
    if not isinstance(reports, list):
        raise TypeError("model_performance has no request_reports")
    matches = [row for row in reports if row.get("request_id") == request_id]
    if len(matches) > 1:
        raise ValueError(f"expected at most one {request_id} request report")
    return matches[0] if matches else None


def _native_request(observation: dict[str, Any]) -> dict[str, Any]:
    request = _request(observation, "native.full_kernel")
    if request is None:
        raise ValueError("expected exactly one native.full_kernel request report")
    return request


def _payload_bytes(observation: dict[str, Any], request_id: str) -> float | None:
    performance = observation.get("model_performance", {})
    for diagnosis in performance.get("diagnoses", []):
        if (
            diagnosis.get("request_id") != request_id
            or diagnosis.get("kind") != "transfer_anomaly"
        ):
            continue
        for value in diagnosis.get("modeled_values", []):
            if value.get("name") == "payload_bytes":
                return float(value["value"])
    return None


def _request_context_digests(request: dict[str, Any]) -> set[str]:
    contexts = request.get("cost_contexts")
    if isinstance(contexts, dict):
        contexts = [contexts]
    if not isinstance(contexts, list):
        return set()
    return {
        str(context["context_digest"])
        for context in contexts
        if isinstance(context, dict) and isinstance(context.get("context_digest"), str)
    }


def _selected_timings(
    phase: dict[str, Any], request: dict[str, Any]
) -> list[dict[str, Any]]:
    """Return all timings selected by this request's cost contexts.

    A phase may retain timings for several contexts.  List order is not an
    execution-selection contract, so never use ``timings[0]`` implicitly.
    """

    timings = phase.get("timings", [])
    if not isinstance(timings, list) or not timings:
        return []
    context_digests = _request_context_digests(request)
    if context_digests:
        matches = [row for row in timings if row.get("context_digest") in context_digests]
        matched_digests = [str(row.get("context_digest")) for row in matches]
        if len(matched_digests) != len(set(matched_digests)):
            raise ValueError(
                f"phase {phase.get('phase_id')} has duplicate selected timing contexts"
            )
        if matches:
            return matches
        raise ValueError(
            f"phase {phase.get('phase_id')} has no timing for request contexts "
            f"{sorted(context_digests)!r}"
        )
    if len(timings) == 1:
        return [timings[0]]
    return []


def _work_bindings(request: dict[str, Any]) -> dict[str, dict[str, Any]]:
    graph = request.get("official_graph")
    if not isinstance(graph, dict):
        return {}
    bindings = graph.get("phase_work_bindings", [])
    if not isinstance(bindings, list):
        return {}
    result: dict[str, dict[str, Any]] = {}
    for binding in bindings:
        if not isinstance(binding, dict) or not isinstance(binding.get("phase_id"), str):
            continue
        result[str(binding["phase_id"])] = binding
    return result


def _timing_snapshot(timing: dict[str, Any], *, selected: bool) -> dict[str, Any]:
    return {
        "context_digest": timing.get("context_digest"),
        "selected_by_request_context": selected,
        "modeled_latency_s": float(timing.get("modeled_latency_s", 0.0)),
        "resources": [
            {
                "resource": resource.get("resource"),
                "service_time_s": resource.get("service_time_s"),
                "offset_s": resource.get("offset_s"),
                "source": resource.get("source"),
            }
            for resource in timing.get("resources", [])
        ],
    }


def _phase_snapshot(phase: dict[str, Any], request: dict[str, Any]) -> dict[str, Any]:
    selected = _selected_timings(phase, request)
    selected_ids = {id(timing) for timing in selected}
    binding = _work_bindings(request).get(str(phase.get("phase_id")), {})
    return {
        "phase_id": phase.get("phase_id"),
        "actor_id": phase.get("actor_id"),
        "placement": phase.get("placement"),
        "work_kinds": phase.get("work_kinds", []),
        "semantic_operation_kinds": phase.get("semantic_operation_kinds", []),
        "work_digest": binding.get("work_digest"),
        "workload": binding.get("workload"),
        "timings": [
            _timing_snapshot(timing, selected=id(timing) in selected_ids)
            for timing in phase.get("timings", [])
        ],
        "selected_modeled_latencies_s": [
            float(timing.get("modeled_latency_s", 0.0)) for timing in selected
        ],
    }


def _request_snapshot(request: dict[str, Any]) -> dict[str, Any]:
    graph = request.get("official_graph")
    phases = [
        _phase_snapshot(phase, request)
        for phase in request.get("phases", [])
        if isinstance(phase, dict)
    ]
    return {
        "request_id": request.get("request_id"),
        "numeric_scope": request.get("numeric_scope"),
        "cost_contexts": request.get("cost_contexts"),
        "whole_kernel": request.get("whole_kernel"),
        "periodic_regions": request.get("periodic_regions"),
        "region_memberships": (
            graph.get("region_memberships", []) if isinstance(graph, dict) else []
        ),
        "phase_count": len(phases),
        "phases": phases,
    }


def _cross_request_phase_contexts(
    native: dict[str, Any], periodic: dict[str, Any] | None
) -> list[dict[str, Any]]:
    if periodic is None:
        return []
    native_phases = {
        str(phase.get("phase_id")): phase
        for phase in native.get("phases", [])
        if isinstance(phase, dict)
    }
    periodic_phases = {
        str(phase.get("phase_id")): phase
        for phase in periodic.get("phases", [])
        if isinstance(phase, dict)
    }
    native_work = _work_bindings(native)
    periodic_work = _work_bindings(periodic)
    rows = []
    for phase_id in sorted(native_phases.keys() & periodic_phases.keys()):
        native_timings = _selected_timings(native_phases[phase_id], native)
        periodic_timings = _selected_timings(periodic_phases[phase_id], periodic)
        native_latencies = [
            float(timing.get("modeled_latency_s", 0.0)) for timing in native_timings
        ]
        periodic_latencies = [
            float(timing.get("modeled_latency_s", 0.0)) for timing in periodic_timings
        ]
        ratios = [
            native_latency / periodic_latency
            for native_latency in native_latencies
            for periodic_latency in periodic_latencies
            if periodic_latency != 0.0
        ]
        rows.append(
            {
                "phase_id": phase_id,
                "same_work_digest": native_work.get(phase_id, {}).get("work_digest")
                == periodic_work.get(phase_id, {}).get("work_digest"),
                "native_workload": native_work.get(phase_id, {}).get("workload"),
                "periodic_workload": periodic_work.get(phase_id, {}).get("workload"),
                "native_selected_latencies_s": native_latencies,
                "periodic_selected_latencies_s": periodic_latencies,
                "native_to_periodic_latency_ratios": ratios,
            }
        )
    return rows


def _top_phases(request: dict[str, Any], limit: int = 3) -> list[dict[str, Any]]:
    result = []
    for phase in request.get("phases", []):
        for timing in _selected_timings(phase, request):
            result.append(
                {
                    "phase_id": phase.get("phase_id"),
                    "actor_id": phase.get("actor_id"),
                    "placement": phase.get("placement"),
                    "work_kinds": phase.get("work_kinds", []),
                    "semantic_operation_kinds": phase.get(
                        "semantic_operation_kinds", []
                    ),
                    "modeled_latency_s": float(
                        timing.get("modeled_latency_s", 0.0)
                    ),
                    "context_digest": timing.get("context_digest"),
                    "resources": [
                        {
                            "resource": resource.get("resource"),
                            "service_time_s": resource.get("service_time_s"),
                        }
                        for resource in timing.get("resources", [])
                    ],
                }
            )
    return sorted(result, key=lambda row: row["modeled_latency_s"], reverse=True)[
        :limit
    ]


def _issue_code(row: dict[str, Any]) -> str:
    error = float(row["signed_relative_error"])
    native = row["native"]
    if abs(error) <= 0.25:
        return "WITHIN_TARGET"
    if error < -0.25:
        if int(native.get("waves", 0)) == 1:
            return "SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION"
        return "MULTI_WAVE_COMPOSITION_UNDERPREDICTION"
    ratio = float(row["model_s"]) / float(row["measured_s"])
    if ratio > 10.0 and int(native.get("waves", 0)) > 1:
        return "ACCESS_OR_MULTIPLICITY_OVERPROJECTION_CANDIDATE"
    if row["family"] == "attention":
        return "PERIODIC_NATIVE_COST_CONTEXT_DIVERGENCE_CANDIDATE"
    return "PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE"


def _issue_explanation(code: str) -> str:
    return {
        "WITHIN_TARGET": "CUPTI 中位数与模型值的绝对相对误差不超过 25%。",
        "SINGLE_WAVE_WORK_UNIT_UNDERPREDICTION": (
            "单 wave 模型显著低于 CUPTI；需区分 CTA 执行边界成本、phase 延迟和不规则访存。"
        ),
        "MULTI_WAVE_COMPOSITION_UNDERPREDICTION": (
            "多 wave 模型显著低于 CUPTI；需同时核查每 wave 成本、实际 residency 和 wave 组合。"
        ),
        "ACCESS_OR_MULTIPLICITY_OVERPROJECTION_CANDIDATE": (
            "多 wave 工作负载被严重高估；需分别核查 Work、访存投影和 region 重复次数的归属。"
        ),
        "PERIODIC_NATIVE_COST_CONTEXT_DIVERGENCE_CANDIDATE": (
            "复合 DAG 的完整 native 预测高于实测；需比较 periodic 与 native 对同一 phase 的 cost context。"
        ),
        "PHASE_WORK_OR_COST_OVERPREDICTION_CANDIDATE": (
            "部分 phase 的工作量、重复次数或 cost 可能高估，需按主导 phase 继续核查。"
        ),
        "CAPTURE_BOUNDARY_AMBIGUOUS": (
            "同一测例的捕获窗口包含额外 CUDA kernel，不能据此归因目标 TileOps kernel。"
        ),
    }[code]


def _load_observations(shards_dir: Path) -> dict[str, dict[str, Any]]:
    index = _read_json(shards_dir / "index.json")
    observations: dict[str, dict[str, Any]] = {}
    for shard in index.get("shards", []):
        payload = _read_json(shards_dir / shard["output"])
        rows = payload.get("profile_observations", [])
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"expected profile observations in {shard['output']}")
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError(f"invalid profile observation in {shard['output']}")
            kernel_class = row.get("kernel_class")
            if not isinstance(kernel_class, str) or kernel_class in observations:
                raise ValueError(
                    f"invalid or duplicate kernel identity: {kernel_class}"
                )
            observations[kernel_class] = row
    return observations


def _stable_workload_identity(value: dict[str, Any]) -> dict[str, Any] | None:
    """Read an explicit prediction-independent workload identity.

    Historical evidence predates this contract.  Missing identities are
    therefore allowed for exploratory diagnosis, but callers must not promote
    that join to a formal comparison.
    """

    identity = value.get("stable_workload_identity")
    if identity is None:
        return None
    if not isinstance(identity, dict):
        raise TypeError("stable_workload_identity is malformed")
    validate_stable_workload_identity(identity)
    return identity


def _prediction_identity(value: dict[str, Any]) -> dict[str, Any] | None:
    identity = value.get("prediction_identity")
    if identity is None:
        return None
    if not isinstance(identity, dict):
        raise TypeError("prediction_identity is malformed")
    validate_prediction_identity(identity)
    return identity


def _measurement_identity(value: dict[str, Any]) -> dict[str, Any] | None:
    identity = value.get("measurement_evidence_identity")
    if identity is None:
        return None
    if not isinstance(identity, dict):
        raise TypeError("measurement_evidence_identity is malformed")
    validate_measurement_evidence_identity(identity)
    return identity


def _require_equal_fact(*, name: str, declared: Any, observed: Any) -> None:
    if declared != observed:
        raise ValueError(f"identity fact mismatch for {name}")


def _verify_stable_identity_facts(
    identity: dict[str, Any],
    *,
    observation: dict[str, Any],
    comparison: dict[str, Any],
    model_environment: dict[str, Any] | None,
    measurement_payload: dict[str, Any] | None,
) -> bool:
    """Bind a valid identity to facts independently observed at both sides."""

    observation_facts = {
        "kernel_class": observation.get("kernel_class"),
        "test_id": observation.get("test_id"),
        "resolved_specialization": observation.get("entry_specialization"),
        "kernel_config": observation.get("kernel_config"),
        "call_arguments": (
            canonical_call_arguments(observation["kernel_call_arguments"])
            if observation.get("kernel_call_arguments") is not None
            else None
        ),
    }
    for name, observed in observation_facts.items():
        if observed is None:
            return False
        _require_equal_fact(name=name, declared=identity[name], observed=observed)
    specialization_evidence = observation.get("specialization_evidence")
    if not isinstance(specialization_evidence, dict):
        return False
    try:
        observed_entry_identity = canonical_semantic_entry_identity(
            specialization_evidence
        )
    except (TypeError, ValueError):
        return False
    _require_equal_fact(
        name="semantic_entry_identity",
        declared=identity["semantic_entry_identity"],
        observed=observed_entry_identity,
    )

    measurement_facts = {
        "kernel_class": comparison.get("kernel_class"),
        "test_id": comparison.get("test_id"),
        "kernel_config": comparison.get("kernel_config"),
        "call_arguments": (
            canonical_call_arguments(comparison["call_arguments"])
            if comparison.get("call_arguments") is not None
            else None
        ),
        "semantic_entry_identity": comparison.get("semantic_entry_identity"),
    }
    for name, observed in measurement_facts.items():
        if observed is None:
            return False
        _require_equal_fact(
            name=f"measurement.{name}", declared=identity[name], observed=observed
        )

    if model_environment is None or measurement_payload is None:
        return False
    model_gpu = model_environment.get("gpu")
    measurement_gpu = measurement_payload.get("gpu_contract")
    compiled = comparison.get("compiled_kernel_identity")
    if not all(isinstance(value, dict) for value in (model_gpu, measurement_gpu, compiled)):
        return False
    device_class = identity["gpu_target"]["device_class"]
    _require_equal_fact(
        name="model.gpu.device_class",
        declared=device_class,
        observed=model_gpu.get("name"),
    )
    _require_equal_fact(
        name="measurement.gpu.device_class",
        declared=device_class,
        observed=measurement_gpu.get("name"),
    )
    architecture = identity["gpu_target"]["architecture"]
    compiled_target = compiled.get("target")
    if not isinstance(compiled_target, str):
        return False
    if architecture not in compiled_target:
        raise ValueError("identity GPU architecture differs from compiled target")
    return True


def _verify_prediction_provenance(
    identity: dict[str, Any], model_environment: dict[str, Any] | None
) -> bool:
    if model_environment is None:
        return False
    tilesight_identity = model_environment.get("tilesight_source_revision")
    if not isinstance(tilesight_identity, str) or not tilesight_identity:
        digest = model_environment.get("tilesight_source_digest")
        tilesight_identity = (
            f"source-sha256:{digest}" if isinstance(digest, str) and digest else None
        )
    authoritative = {
        "adapter_revision": model_environment.get("adapter_revision"),
        "tilesight_revision": tilesight_identity,
        "calibration_digest": model_environment.get("calibration_profile_digest"),
    }
    if any(value is None for value in authoritative.values()):
        return False
    for name, observed in authoritative.items():
        _require_equal_fact(name=name, declared=identity[name], observed=observed)
    return True


def _measurement_run_payload(summary: dict[str, Any]) -> dict[str, Any] | None:
    run_identity = summary.get("environment", {}).get("run_identity")
    if not isinstance(run_identity, dict) or not isinstance(
        run_identity.get("payload"), dict
    ):
        return None
    if run_identity.get("run_identity_digest") != stable_json_digest(
        run_identity["payload"]
    ):
        raise ValueError("measurement run identity digest mismatch")
    return run_identity


def _verify_measurement_provenance(
    identity: dict[str, Any], run_identity: dict[str, Any] | None
) -> bool:
    if run_identity is None:
        return False
    payload = run_identity["payload"]
    gpu = payload.get("gpu_contract")
    contract = payload.get("measurement_contract")
    if not isinstance(gpu, dict) or not isinstance(contract, dict):
        return False
    authoritative = {
        "gpu_uuid": gpu.get("uuid"),
        "measurement_contract_digest": stable_json_digest(contract),
        "run_digest": run_identity.get("run_identity_digest"),
    }
    if any(value is None for value in authoritative.values()):
        return False
    for name, observed in authoritative.items():
        _require_equal_fact(name=name, declared=identity[name], observed=observed)
    return True


def build_analysis(
    *,
    model_shards_dir: Path,
    cupti_summary_path: Path,
    model_environment_path: Path | None = None,
    model_summary_path: Path | None = None,
) -> dict[str, Any]:
    summary = _read_json(cupti_summary_path)
    if summary.get("formal_acceptance_eligible") is True:
        summary_payload = {
            key: value for key, value in summary.items() if key != "summary_digest"
        }
        if summary.get("summary_digest") != stable_json_digest(summary_payload):
            raise ValueError("formal CUPTI summary digest mismatch")
    observations = _load_observations(model_shards_dir)
    if model_summary_path is not None:
        model_summary = _read_json(model_summary_path)
        identity_records = {
            row["kernel_class"]: row for row in model_summary.get("records", [])
        }
        for kernel_class, observation in tuple(observations.items()):
            record = identity_records.get(kernel_class)
            if record is None:
                continue
            if record.get("test_id") != observation.get("test_id"):
                raise ValueError("model summary test identity differs from shard")
            observations[kernel_class] = {
                **observation,
                "stable_workload_identity": record.get(
                    "stable_workload_identity"
                ),
                "prediction_identity": record.get("prediction_identity"),
            }
    model_environment = (
        _read_json(model_environment_path)
        if model_environment_path is not None
        else None
    )
    measurement_run_identity = _measurement_run_payload(summary)
    measurement_payload = (
        measurement_run_identity["payload"]
        if measurement_run_identity is not None
        else None
    )
    comparison_rows = summary.get("comparable_rows", [])
    if not isinstance(comparison_rows, list):
        raise TypeError("CUPTI summary has no comparable row list")
    summary_identities = [
        _stable_workload_identity(row) for row in comparison_rows
    ]
    observation_identities = {
        kernel_class: _stable_workload_identity(observation)
        for kernel_class, observation in observations.items()
    }
    cross_version_identity_verified = bool(comparison_rows) and all(
        identity is not None for identity in summary_identities
    )
    if cross_version_identity_verified:
        stable_observations: dict[str, dict[str, Any]] = {}
        for kernel_class, identity in observation_identities.items():
            if identity is None:
                continue
            digest = str(identity["identity_digest"])
            if digest in stable_observations:
                raise ValueError(f"duplicate stable workload identity: {digest}")
            stable_observations[digest] = observations[kernel_class]
    else:
        stable_observations = {}
    prediction_identity_results: list[bool] = []
    measurement_identity_results: list[bool] = []
    stable_fact_results: list[bool] = []
    rows: list[dict[str, Any]] = []
    for comparison, summary_identity in zip(
        comparison_rows, summary_identities, strict=True
    ):
        kernel_class = comparison["kernel_class"]
        if cross_version_identity_verified:
            assert summary_identity is not None
            digest = str(summary_identity["identity_digest"])
            if digest not in stable_observations:
                raise ValueError(
                    "CUPTI workload identity has no exact model observation: "
                    f"{digest}"
                )
            observation = stable_observations[digest]
            if _stable_workload_identity(observation) != summary_identity:
                raise ValueError(f"stable workload identity mismatch: {digest}")
        else:
            # Historical summaries did not retain a prediction-independent
            # identity.  Class-name joining is permitted only to construct a
            # visibly provisional diagnostic report.
            observation = observations[kernel_class]
        request = _native_request(observation)
        prediction_identity = _prediction_identity(observation)
        measurement_identity = _measurement_identity(comparison)
        if summary_identity is None:
            stable_fact_results.append(False)
            prediction_identity_results.append(False)
            measurement_identity_results.append(False)
        else:
            stable_digest = str(summary_identity["identity_digest"])
            stable_fact_results.append(
                _verify_stable_identity_facts(
                    summary_identity,
                    observation=observation,
                    comparison=comparison,
                    model_environment=model_environment,
                    measurement_payload=measurement_payload,
                )
            )
            if prediction_identity is None:
                prediction_identity_results.append(False)
            else:
                if (
                    prediction_identity["stable_workload_identity_digest"]
                    != stable_digest
                ):
                    raise ValueError("prediction identity points to another workload")
                if prediction_identity["model_request_digest"] != stable_json_digest(
                    request
                ):
                    raise ValueError("prediction identity model request digest mismatch")
                prediction_identity_results.append(
                    _verify_prediction_provenance(
                        prediction_identity, model_environment
                    )
                )
            if measurement_identity is None:
                measurement_identity_results.append(False)
            else:
                if (
                    measurement_identity["stable_workload_identity_digest"]
                    != stable_digest
                ):
                    raise ValueError("measurement identity points to another workload")
                compiled = comparison.get("compiled_kernel_identity")
                if not isinstance(compiled, dict) or (
                    measurement_identity["compiled_kernel_identity"] != compiled
                ):
                    raise ValueError("measurement compiled kernel identity mismatch")
                if (
                    measurement_identity["exact_cuda_symbol"]
                    != comparison.get("cupti_kernel_name")
                ):
                    raise ValueError("measurement exact CUDA symbol mismatch")
                if measurement_identity["launch_signature"] != compiled.get(
                    "observed_launch_signature"
                ):
                    raise ValueError("measurement launch signature mismatch")
                measurement_identity_results.append(
                    _verify_measurement_provenance(
                        measurement_identity, measurement_run_identity
                    )
                )
        periodic_request = _request(observation, "periodic.primary")
        whole = request.get("whole_kernel")
        if not isinstance(whole, dict):
            raise TypeError(f"native request has no whole_kernel: {kernel_class}")
        source_summary_model_s = float(comparison["model_s"])
        current_model_s = float(whole["kernel_body_s"])
        measured_s = float(comparison["measured_s"])
        if measured_s <= 0.0:
            raise ValueError(f"CUPTI duration must be positive: {kernel_class}")
        signed_relative_error = (current_model_s - measured_s) / measured_s
        row = {
            **comparison,
            # CUPTI summaries freeze the model value that was present when the
            # measurement inventory was created. A remediation analysis joins
            # the same immutable CUPTI evidence to a newer model scan, so the
            # active comparison must come from the selected native request in
            # ``model_shards_dir``. Keep the frozen value for provenance.
            "source_summary_model_s": source_summary_model_s,
            "model_s": current_model_s,
            "signed_relative_error": signed_relative_error,
            "absolute_relative_error": abs(signed_relative_error),
            "within_25_percent": abs(signed_relative_error) <= 0.25,
            "kernel_config": observation.get("kernel_config", {}),
            "kernel_call_arguments": observation.get("kernel_call_arguments", {}),
            "modeled_payload_bytes": _payload_bytes(
                observation, "native.full_kernel"
            ),
            "native": {
                key: whole.get(key)
                for key in (
                    "work_units",
                    "active_work_units",
                    "wave_capacity",
                    "waves",
                    "full_waves",
                    "tail_work_units",
                    "resident_ctas_per_sm",
                    "effective_resident_ctas_per_sm",
                    "per_work_unit_s",
                    "resident_group_s",
                    "tail_wave_s",
                    "kernel_body_s",
                )
            },
            "phase_count": len(request.get("phases", [])),
            "top_modeled_phases": _top_phases(request),
            "model_requests": {
                "native.full_kernel": _request_snapshot(request),
                "periodic.primary": (
                    _request_snapshot(periodic_request)
                    if periodic_request is not None
                    else None
                ),
            },
            "cross_request_phase_contexts": _cross_request_phase_contexts(
                request, periodic_request
            ),
        }
        row["issue_code"] = _issue_code(row)
        row["issue_explanation"] = _issue_explanation(row["issue_code"])
        evidence_flags = []
        if int(row["native"].get("resident_ctas_per_sm") or 0) == 1:
            evidence_flags.append("RESIDENCY_ONE")
        if float(row["model_s"]) < 2.0e-6:
            evidence_flags.append("MODEL_BELOW_2_US")
        if (
            int(row["native"].get("waves") or 0) == 1
            and int(row["native"].get("active_work_units") or 0)
            < int(row["native"].get("wave_capacity") or 0)
        ):
            evidence_flags.append("UNDERFILLED_GRID")
        row["evidence_flags"] = evidence_flags
        row["analysis_confidence"] = (
            "computed_under_legacy_activity_contract_exploratory"
            if row["issue_code"] == "WITHIN_TARGET"
            else "mechanical_grouping_requires_case_analysis"
        )
        rows.append(row)

    not_comparable = []
    for failure in summary.get("not_comparable_rows", []):
        row = dict(failure)
        status = str(row.get("status", "capture_failed"))
        row["issue_code"] = (
            "CAPTURE_BOUNDARY_AMBIGUOUS"
            if "exactly one kernel" in str(row.get("error_message", ""))
            else f"CUPTI_{status.upper()}"
        )
        row["issue_explanation"] = (
            _issue_explanation("CAPTURE_BOUNDARY_AMBIGUOUS")
            if row["issue_code"] == "CAPTURE_BOUNDARY_AMBIGUOUS"
            else "CUPTI 捕获未形成可比较结果；保留原始状态和错误，不推断数值模型根因。"
        )
        row["analysis_confidence"] = "confirmed_capture_contract_failure"
        not_comparable.append(row)

    failing = [row for row in rows if row["issue_code"] != "WITHIN_TARGET"]
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in failing:
        grouped[row["issue_code"]].append(row)
    issue_groups = []
    for code, group in sorted(grouped.items()):
        issue_groups.append(
            {
                "issue_code": code,
                "explanation": _issue_explanation(code),
                "case_count": len(group),
                "families": dict(sorted(Counter(row["family"] for row in group).items())),
                "median_absolute_relative_error": median(
                    float(row["absolute_relative_error"]) for row in group
                ),
                "mean_absolute_relative_error": fmean(
                    float(row["absolute_relative_error"]) for row in group
                ),
                "kernel_classes": sorted(row["kernel_class"] for row in group),
            }
        )
    if not_comparable:
        issue_groups.append(
            {
                "issue_code": "CUPTI_NOT_COMPARABLE",
                "explanation": "CUPTI 捕获未满足可比较合同，按原始状态逐项保留。",
                "case_count": len(not_comparable),
                "families": {},
                "kernel_classes": sorted(
                    str(row.get("kernel_class")) for row in not_comparable
                ),
            }
        )
    evidence_status = str(summary.get("evidence_status", "exploratory"))
    formal_measurement_eligible = bool(
        summary.get("formal_acceptance_eligible", False)
    )
    stable_identity_payload_joined = cross_version_identity_verified
    cross_version_identity_verified = (
        stable_identity_payload_joined
        and bool(rows)
        and all(stable_fact_results)
    )
    prediction_identity_verified = bool(rows) and all(prediction_identity_results)
    measurement_identity_verified = bool(rows) and all(measurement_identity_results)
    formal_comparison_eligible = (
        formal_measurement_eligible
        and cross_version_identity_verified
        and prediction_identity_verified
        and measurement_identity_verified
    )
    counts = {
        **summary.get("counts", {}),
        "within_25_percent": len(rows) - len(failing),
        "over_25_percent": len(failing),
        "analyzed_over_25_percent": len(failing),
        "classified_not_comparable": len(not_comparable),
    }
    shard_index = _read_json(model_shards_dir / "index.json")
    shard_files = [
        model_shards_dir / str(row["output"])
        for row in shard_index.get("shards", [])
    ]
    analysis = {
        "schema_version": "tileops-model-cupti-baseline-analysis/v1",
        "evidence_status": evidence_status,
        "measurement_evidence_formal": formal_measurement_eligible,
        "cross_version_identity_verified": cross_version_identity_verified,
        "stable_identity_payload_joined": stable_identity_payload_joined,
        "prediction_identity_verified": prediction_identity_verified,
        "measurement_identity_verified": measurement_identity_verified,
        "formal_comparison_eligible": formal_comparison_eligible,
        "comparison_status": (
            "formal" if formal_comparison_eligible else "provisional"
        ),
        # A formal measurement and an exact cross-version join are still only
        # regression evidence until the unseen scale inventory is frozen and
        # revealed under its own contract.
        "formal_acceptance_eligible": False,
        "unmet_gates": sorted(
            (
                []
                if formal_measurement_eligible
                else [
                "compiled_artifact_exact_symbol_binding",
                "immutable_resume_identity_and_artifact_validation",
                "capture_interval_gpu_interference_monitoring",
                ]
            )
            + (
                []
                if cross_version_identity_verified
                else ["stable_workload_identity_exact_join"]
            )
            + (
                []
                if prediction_identity_verified
                else ["prediction_identity_exact_binding"]
            )
            + (
                []
                if measurement_identity_verified
                else ["measurement_evidence_identity_exact_binding"]
            )
            + ["unseen_scale_acceptance_inventory"]
        ),
        # Formal CUPTI evidence may precede the final frozen short/medium/long
        # remediation inventory. Keep that concern separate from measurement
        # evidence eligibility.
        "remediation_acceptance_inventory_frozen": False,
        "source_summary": str(cupti_summary_path.resolve()),
        "source_summary_digest": summary.get("summary_digest"),
        "model_shards_dir": str(model_shards_dir.resolve()),
        "input_artifacts": {
            "cupti_summary_sha256": file_sha256(cupti_summary_path),
            "model_shard_index_sha256": file_sha256(model_shards_dir / "index.json"),
            "model_shards": [
                {"path": path.name, "sha256": file_sha256(path)}
                for path in shard_files
            ],
            "model_environment_sha256": (
                file_sha256(model_environment_path)
                if model_environment_path is not None
                else None
            ),
            "model_summary_sha256": (
                file_sha256(model_summary_path)
                if model_summary_path is not None
                else None
            ),
        },
        "environment": summary.get("environment"),
        "source_size_groups": summary.get("by_input_size_tier", []),
        "source_duration_groups": summary.get("by_duration_band", []),
        "source_family_groups": summary.get("by_family", []),
        "counts": counts,
        "issue_groups": issue_groups,
        "evidence_flag_counts": dict(
            sorted(
                Counter(
                    flag
                    for row in rows
                    for flag in row.get("evidence_flags", [])
                ).items()
            )
        ),
        "comparable_cases": rows,
        "not_comparable_cases": not_comparable,
    }
    analysis["analysis_digest"] = stable_json_digest(analysis)
    return analysis


def _markdown(analysis: dict[str, Any]) -> str:
    counts = analysis["counts"]
    lines = [
        "# TileOps 全仓模型时间与 CUPTI 实测诊断基线",
        "",
        (
            "> 本文只记录冻结代码上的实验事实、误差形态和待验证假设，不包含模型修改。"
            f"测量证据正式资格={analysis['measurement_evidence_formal']}，"
            f"稳定 workload 身份连接={analysis['cross_version_identity_verified']}，"
            f"跨版本比较状态={analysis['comparison_status']}。"
        ),
        "",
        f"- `analysis_digest={analysis['analysis_digest']}`",
        f"- `comparison_status={analysis['comparison_status']}`",
        f"- `measurement_evidence_formal={analysis['measurement_evidence_formal']}`",
        f"- `cross_version_identity_verified={analysis['cross_version_identity_verified']}`",
        f"- `prediction_identity_verified={analysis['prediction_identity_verified']}`",
        f"- `measurement_identity_verified={analysis['measurement_identity_verified']}`",
        f"- `formal_comparison_eligible={analysis['formal_comparison_eligible']}`",
        f"- `formal_acceptance_eligible={analysis['formal_acceptance_eligible']}`",
        "",
        "## 结果摘要",
        "",
        f"- 模型侧候选：{counts['expected']} 个 kernel class。",
        f"- 满足旧版单 activity 合同的可比候选：{counts['comparable']} 个；不可比：{counts['not_comparable']} 个。",
        f"- 误差不超过 25%：{counts['within_25_percent']} 个。",
        f"- 误差超过 25%：{counts['over_25_percent']} 个，已逐项归类 {counts['analyzed_over_25_percent']} 个。",
        "",
        "这里的 CUPTI 时间是 GPU kernel activity 时长，不含 Python 调用和 CPU 提交时间。",
        "模型值固定取完整 native 请求的 `kernel_body_s`，不使用 II 代替完整 kernel 时间。",
        "每个 case 的 JSON 同时保留 periodic/native request、全部 timing context、Work binding 和 region membership。",
        "",
        "## 问题分组",
        "",
        "| 问题代码 | 数量 | 说明 |",
        "|---|---:|---|",
    ]
    for group in analysis["issue_groups"]:
        lines.append(
            f"| `{group['issue_code']}` | {group['case_count']} | {group['explanation']} |"
        )
    lines.extend(
        [
            "",
            (
                "这些代码是审计入口，不是未经验证的根因结论。尤其是执行下界、动态次数和复合 DAG "
                "问题，必须分别用独立 microbenchmark 或 graph 审计确认后才能进入实现。"
            ),
            "",
            "## 逐项结果",
            "",
            "| kernel | family | 模型 (us) | CUPTI 中位数 [P10, P90] (us) | 误差 | waves | phases | 归类 |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    rows = sorted(
        analysis["comparable_cases"],
        key=lambda row: float(row["absolute_relative_error"]),
        reverse=True,
    )
    for row in rows:
        lines.append(
            f"| `{row['kernel_class']}` | {row['family']} | {row['model_s'] * 1e6:.3f} | "
            f"{row['measured_s'] * 1e6:.3f} [{row['cupti_p10_s'] * 1e6:.3f}, "
            f"{row['cupti_p90_s'] * 1e6:.3f}] | {row['signed_relative_error']:+.1%} | "
            f"{row['native'].get('waves')} | {row['phase_count']} | `{row['issue_code']}` |"
        )
    lines.extend(
        [
            "",
            "## 不可比较的捕获",
            "",
            "| kernel | 原因 |",
            "|---|---|",
        ]
    )
    for row in analysis["not_comparable_cases"]:
        message = str(row.get("error_message", "")).replace("|", "\\|")
        lines.append(f"| `{row.get('kernel_class')}` | {message} |")
    lines.extend(
        [
            "",
            "## 规模字段的限制",
            "",
            (
                "`logical_tensor_argument_bytes_per_launch` 只统计调用时已经存在的输入张量。"
                "对只生成输出的 kernel，它可能是 0，因此不能单独代表工作规模。报告同时保留模型侧的 "
                "`modeled_payload_bytes`、work units、waves 和具体参数；后续规模分组应改用语义工作量，"
                "不能根据输入字节数做模型修补。"
            ),
            "",
            (
                "完整实验环境、每次 CUPTI 采样的均值/中位数/标准差/极值、产物 SHA-256、"
                "kernel 参数、主导 phase 和 native wave 信息保存在同名 JSON/CSV 文件中。"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def _flat_rows(analysis: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "evidence_status": analysis["evidence_status"],
            "analysis_digest": analysis["analysis_digest"],
            "comparison_status": analysis["comparison_status"],
            "measurement_evidence_formal": analysis["measurement_evidence_formal"],
            "cross_version_identity_verified": analysis[
                "cross_version_identity_verified"
            ],
            "prediction_identity_verified": analysis[
                "prediction_identity_verified"
            ],
            "measurement_identity_verified": analysis[
                "measurement_identity_verified"
            ],
            "formal_comparison_eligible": analysis["formal_comparison_eligible"],
            "formal_acceptance_eligible": analysis["formal_acceptance_eligible"],
            "kernel_class": row["kernel_class"],
            "test_id": row["test_id"],
            "family": row["family"],
            "model_us": row["model_s"] * 1e6,
            "cupti_median_us": row["measured_s"] * 1e6,
            "cupti_p10_us": row["cupti_p10_s"] * 1e6,
            "cupti_p90_us": row["cupti_p90_s"] * 1e6,
            "signed_relative_error": row["signed_relative_error"],
            "within_25_percent": row["within_25_percent"],
            "waves": row["native"].get("waves"),
            "work_units": row["native"].get("work_units"),
            "phase_count": row["phase_count"],
            "issue_code": row["issue_code"],
        }
        for row in analysis["comparable_cases"]
    ]


def verify_analysis_artifact_contract(
    analysis: dict[str, Any],
    flat_rows: list[dict[str, Any]],
    markdown: str,
) -> None:
    """Ensure JSON, CSV rows, and Markdown expose identical eligibility."""

    claimed_digest = analysis.get("analysis_digest")
    payload = {key: value for key, value in analysis.items() if key != "analysis_digest"}
    if claimed_digest != stable_json_digest(payload):
        raise ValueError("analysis digest mismatch")
    shared_fields = (
        "analysis_digest",
        "comparison_status",
        "measurement_evidence_formal",
        "cross_version_identity_verified",
        "prediction_identity_verified",
        "measurement_identity_verified",
        "formal_comparison_eligible",
        "formal_acceptance_eligible",
    )
    for row in flat_rows:
        for field in shared_fields:
            if row.get(field) != analysis.get(field):
                raise ValueError(f"CSV eligibility field drifted: {field}")
    for field in shared_fields:
        marker = f"{field}={analysis[field]}"
        if marker not in markdown:
            raise ValueError(f"Markdown eligibility marker is missing: {field}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-shards-dir", type=Path, required=True)
    parser.add_argument("--cupti-summary", type=Path, required=True)
    parser.add_argument("--model-environment", type=Path)
    parser.add_argument("--model-summary", type=Path)
    parser.add_argument("--output-prefix", type=Path, required=True)
    arguments = parser.parse_args()
    analysis = build_analysis(
        model_shards_dir=arguments.model_shards_dir,
        cupti_summary_path=arguments.cupti_summary,
        model_environment_path=arguments.model_environment,
        model_summary_path=arguments.model_summary,
    )
    arguments.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    markdown = _markdown(analysis)
    flat_rows = _flat_rows(analysis)
    verify_analysis_artifact_contract(analysis, flat_rows, markdown)
    arguments.output_prefix.with_suffix(".json").write_text(
        json.dumps(analysis, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    arguments.output_prefix.with_suffix(".md").write_text(
        markdown, encoding="utf-8"
    )
    fields = list(flat_rows[0]) if flat_rows else ["kernel_class"]
    with arguments.output_prefix.with_suffix(".csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat_rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
