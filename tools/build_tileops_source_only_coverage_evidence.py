"""Build deterministic, identity-reconciled source-only TileOps evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCANNER_PATHS = (
    REPO_ROOT / "tools/tileops_scan_pytest_plugin.py",
    REPO_ROOT / "tools/source_only_tileops_plugin.py",
    REPO_ROOT / "tools/run_source_only_tileops_scan.py",
    REPO_ROOT / "tools/build_tileops_source_only_coverage_evidence.py",
)


def _canonical_digest(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_tree_identity(root: Path) -> dict[str, object]:
    files = sorted(root.rglob("*.py"))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "python_file_count": len(files),
        "sha256": digest.hexdigest(),
    }


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _finite_nonnegative(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and math.isfinite(float(value))
        and value >= 0
    )


def _validate_complete(observation: dict[str, Any]) -> dict[str, Any]:
    """Prove semantic Work, cost, topology and submitted Timing closure."""

    label = observation.get("kernel_class", "<unknown>")
    _require(
        observation.get("numeric_device_execution") is False,
        f"{label}: device execution occurred",
    )
    _require(
        observation.get("kernel_boundary_policy") == "stop_at_first_kernel_call",
        f"{label}: wrong scanner boundary",
    )
    _require(
        observation.get("physical_overlay_present") is False,
        f"{label}: lower-level artifact was consumed",
    )
    _require(
        observation.get("entry_provider_status") == "single",
        f"{label}: entry is not unique",
    )
    _require(
        observation.get("entry_candidate_count") == 1,
        f"{label}: candidate count is not one",
    )
    _require(
        observation.get("source_dag_status") == "complete",
        f"{label}: source DAG is incomplete",
    )
    _require(
        not observation.get("source_blocking_reasons"),
        f"{label}: source blockers remain",
    )
    _require(
        observation.get("native_status") == "complete",
        f"{label}: native result is incomplete",
    )
    contextual_cost = (
        observation.get("cost_probe_status") != "complete"
        and observation.get("execution_kind") == "persistent_grid"
        and bool(observation.get("native_operation_cost_digest"))
        and bool(observation.get("native_memory_cost_digest"))
    )
    _require(
        observation.get("cost_probe_status") == "complete" or contextual_cost,
        f"{label}: official cost closure is incomplete",
    )

    semantic_operations = observation.get("semantic_operation_ids") or []
    semantic_accesses = observation.get("semantic_access_ids") or []
    source_phases = observation.get("source_phase_ids") or []
    _require(
        len(semantic_operations) == len(set(semantic_operations)),
        f"{label}: duplicate semantic operations",
    )
    _require(
        len(semantic_accesses) == len(set(semantic_accesses)),
        f"{label}: duplicate semantic accesses",
    )
    _require(
        len(source_phases) == len(set(source_phases)),
        f"{label}: duplicate source phases",
    )
    _require(
        set(observation.get("source_work_operation_ids") or [])
        == set(semantic_operations),
        f"{label}: Work does not cover semantic operations",
    )
    _require(
        set(observation.get("source_work_phase_ids") or []) == set(source_phases),
        f"{label}: Work does not cover source phases",
    )

    accounting = observation.get("source_work_accounting") or []
    accounting_ids = [item.get("semantic_operation_id") for item in accounting]
    _require(
        len(accounting_ids) == len(set(accounting_ids)),
        f"{label}: duplicate Work accounting",
    )
    _require(
        set(accounting_ids) == set(semantic_operations),
        f"{label}: Work accounting is not exact",
    )
    _require(
        all(item.get("phase_id") in set(source_phases) for item in accounting),
        f"{label}: Work accounting names an unknown phase",
    )
    _require(
        bool(observation.get("source_work_multiplicity_digest")),
        f"{label}: Work multiplicity lacks a digest",
    )

    operation_phases = observation.get("operation_cost_phases") or []
    memory_phases = observation.get("memory_cost_phases") or []
    _require(
        contextual_cost
        or {item.get("phase_id") for item in operation_phases} == set(source_phases),
        f"{label}: operation cost phase cover is not exact",
    )
    _require(
        contextual_cost
        or {item.get("phase_id") for item in memory_phases} == set(source_phases),
        f"{label}: memory cost phase cover is not exact",
    )
    _require(
        contextual_cost
        or all(item.get("status") != "unsupported" for item in operation_phases),
        f"{label}: unsupported operation cost remains",
    )
    _require(
        all(item.get("status") != "unsupported" for item in memory_phases),
        f"{label}: unsupported memory cost remains",
    )

    binding_count = 0
    normalization_count = 0
    low_confidence_count = 0
    for phase in operation_phases:
        if contextual_cost:
            continue
        expected_by_resource: Counter[str] = Counter()
        for operation in phase.get("operations") or []:
            normalizations = operation.get("dtype_normalizations") or []
            normalization_count += len(normalizations)
            low_confidence_count += sum(
                item.get("confidence") == "low" for item in normalizations
            )
            for binding in operation.get("bindings") or []:
                binding_count += 1
                service = binding.get("per_sm_service_s")
                whole = binding.get("whole_device_service_s")
                scale = binding.get("per_sm_scale")
                _require(
                    _finite_nonnegative(service)
                    and _finite_nonnegative(whole)
                    and _finite_nonnegative(scale),
                    f"{label}: invalid official operation service",
                )
                _require(
                    math.isclose(
                        float(service),
                        float(whole) * float(scale),
                        rel_tol=1e-10,
                        abs_tol=1e-18,
                    ),
                    f"{label}: official service projection is not reproducible",
                )
                expected_by_resource[str(binding.get("engine"))] += float(service)
        actual_by_resource = {
            str(item.get("resource")): float(item.get("service_time_s"))
            for item in phase.get("resources") or []
        }
        _require(
            set(actual_by_resource) == set(expected_by_resource),
            f"{label}: operation Timing resources differ from bindings",
        )
        _require(
            all(
                math.isclose(
                    actual_by_resource[key], value, rel_tol=1e-10, abs_tol=1e-18
                )
                for key, value in expected_by_resource.items()
            ),
            f"{label}: operation Timing is not the sum of bindings",
        )

    access_dispositions = observation.get("memory_access_dispositions") or []
    disposition_access_ids = [
        item.get("semantic_access_id") for item in access_dispositions
    ]
    _require(
        len(disposition_access_ids) == len(set(disposition_access_ids)),
        f"{label}: duplicate memory dispositions",
    )
    _require(
        set(disposition_access_ids) == set(semantic_accesses),
        f"{label}: memory dispositions are not an exact access cover",
    )
    for phase in memory_phases:
        _require(
            all(
                _finite_nonnegative(item.get("service_time_s"))
                for item in phase.get("resources") or []
            ),
            f"{label}: invalid memory service",
        )

    plan = observation.get("execution_region_plan") or {}
    expected_topology = plan.get("topology_expected_fact_ids") or []
    actual_topology = plan.get("topology_disposition_ids") or []
    _require(
        len(actual_topology) == len(set(actual_topology)),
        f"{label}: duplicate topology dispositions",
    )
    _require(
        set(actual_topology) == set(expected_topology),
        f"{label}: topology is not an exact source-fact cover",
    )
    _require(bool(plan.get("topology_digest")), f"{label}: topology digest is absent")
    _require(
        bool(plan.get("multiplicity_digest")),
        f"{label}: multiplicity digest is absent",
    )
    _require(bool(plan.get("nodes")), f"{label}: execution region tree is absent")
    has_persistent_loop = any(
        item.get("loop_kind") == "persistent"
        for item in observation.get("semantic_loops") or []
    )
    if has_persistent_loop:
        _require(
            plan.get("persistent_policy")
            in {"native_assignment", "serial_source"}
            and bool(plan.get("persistent_policy_evidence_ids"))
            and bool(plan.get("persistent_policy_reason")),
            f"{label}: persistent source lacks a typed composition policy",
        )
    else:
        _require(
            plan.get("persistent_policy") == "not_applicable",
            f"{label}: non-persistent source selected a persistent policy",
        )
    for item in plan.get("topology") or []:
        if item.get("source_kind") != "control":
            continue
        dependency_kinds = set(item.get("condition_dependency_kinds") or [])
        launch_proofs = item.get("launch_invariance_proof_ids") or []
        if item.get("disposition") == "scenario_predicate":
            _require(
                bool(item.get("condition_expr_id"))
                and bool(launch_proofs)
                and not dependency_kinds.intersection(
                    {"axis", "memory_state", "effect", "unresolved"}
                ),
                f"{label}: scenario predicate lacks launch-invariance proof",
            )
        if dependency_kinds.intersection({"memory_state", "effect"}):
            _require(
                item.get("disposition") != "scenario_predicate"
                and not launch_proofs,
                f"{label}: runtime-data predicate became a launch scenario",
            )

    region = observation.get("native_region") or {}
    region_phases = region.get("phase_ids") or []
    persistent_assignment = observation.get("native_persistent_assignment") or {}
    excluded_phases = {
        phase_id
        for alternative in persistent_assignment.get("guarded_alternatives") or []
        for phase_id in alternative.get("excluded_phase_ids") or []
    }
    _require(
        set(region_phases).isdisjoint(excluded_phases)
        and set(region_phases) | excluded_phases == set(source_phases),
        f"{label}: executable and proved-excluded RegionIR phases are not an exact cover",
    )
    _require(
        region.get("topology_digest") == plan.get("topology_digest"),
        f"{label}: RegionIR topology digest differs from the plan",
    )
    _require(
        bool(region.get("multiplicity_digest"))
        and bool(observation.get("native_execution_plan_digest")),
        f"{label}: effective RegionIR multiplicity/plan digest is absent",
    )
    _require(
        plan.get("plan_digest") == observation.get("native_execution_plan_digest"),
        f"{label}: reported execution plan is not the plan consumed by native lowering",
    )
    _require(
        plan.get("multiplicity_digest") == region.get("multiplicity_digest"),
        f"{label}: RegionIR and reported execution plan use different multiplicity ledgers",
    )
    _require(
        set(region.get("topology_disposition_ids") or []) == set(expected_topology),
        f"{label}: RegionIR topology identities differ from the plan",
    )

    timings = observation.get("native_phase_timings") or []
    timing_occurrences = [item.get("occurrence_id") for item in timings]
    _require(
        len(timing_occurrences) == len(set(timing_occurrences)),
        f"{label}: duplicate submitted Timing occurrences",
    )
    _require(
        {item.get("source_phase_id") for item in timings} == set(region_phases),
        f"{label}: submitted Timing phase cover is not exact",
    )
    for timing in timings:
        _require(
            _finite_nonnegative(timing.get("latency_s")),
            f"{label}: invalid submitted phase latency",
        )
        _require(
            all(
                _finite_nonnegative(resource[1])
                and _finite_nonnegative(resource[2])
                for resource in timing.get("resources") or []
            ),
            f"{label}: invalid submitted resource Timing",
        )
        _require(
            timing.get("operation_status") != "unsupported"
            and timing.get("memory_status") != "unsupported",
            f"{label}: submitted contextual Timing is unsupported",
        )

    scenario_results = observation.get("native_scenario_results") or []
    if scenario_results:
        _require(
            observation.get("latency_scope") == "scenario_range",
            f"{label}: scenario results are not reported as a range",
        )
        plan_scenarios = {
            item["scenario_id"]: item for item in plan.get("scenarios") or []
        }
        scenario_control_ids = {
            item["source_fact_id"]
            for item in plan.get("topology") or []
            if item.get("source_kind") == "control"
            and item.get("disposition") == "scenario_predicate"
        }
        expected_scenario_count = 2 ** len(scenario_control_ids)
        _require(
            len(scenario_results) == expected_scenario_count,
            f"{label}: whole-kernel scenario count is not exhaustive",
        )
        _require(
            len({item["scenario_id"] for item in scenario_results})
            == len(scenario_results),
            f"{label}: duplicate whole-kernel scenario IDs",
        )
        active_union: set[str] = set()
        scenario_latencies = []
        timing_by_phase = {
            item["source_phase_id"]: item for item in timings
        }
        for item in scenario_results:
            selected = item.get("selected_scenario_ids") or []
            selected_controls = {
                plan_scenarios[scenario_id]["predicate_control_ids"][0]
                for scenario_id in selected
                if scenario_id in plan_scenarios
            }
            _require(
                len(selected) == len(scenario_control_ids)
                and selected_controls == scenario_control_ids,
                f"{label}: scenario does not select one alternative per predicate",
            )
            active = item.get("active_phase_ids") or []
            _require(
                bool(active) and set(active) <= set(region_phases),
                f"{label}: scenario active phase set is invalid",
            )
            active_union.update(active)
            _require(
                item.get("submitted_timing_digest")
                == _canonical_digest(
                    [
                        timing_by_phase[phase_id]
                        for phase_id in active
                        if phase_id in timing_by_phase
                    ]
                ),
                f"{label}: scenario Timing digest cannot be reproduced",
            )
            _require(
                item.get("official_callable")
                == "tilesight.tilesight_new_api.native_executor.model_native",
                f"{label}: scenario was not submitted to official model_native",
            )
            _require(
                _finite_nonnegative(item.get("kernel_body_s")),
                f"{label}: invalid scenario latency",
            )
            scenario_latencies.append(float(item["kernel_body_s"]))
        _require(
            active_union == set(region_phases),
            f"{label}: scenario set does not cover all executable phases",
        )
        _require(
            math.isclose(
                min(scenario_latencies),
                min(float(observation["latency_best_s"]), float(observation["latency_worst_s"])),
                rel_tol=1e-12,
                abs_tol=1e-18,
            )
            and math.isclose(
                max(scenario_latencies),
                max(float(observation["latency_best_s"]), float(observation["latency_worst_s"])),
                rel_tol=1e-12,
                abs_tol=1e-18,
            ),
            f"{label}: scenario range differs from the reported latency range",
        )

    best = float(observation["latency_best_s"])
    worst = float(observation["latency_worst_s"])
    _require(
        all(math.isfinite(value) and value > 0.0 for value in (best, worst)),
        f"{label}: final latency is not finite and positive",
    )
    return {
        "semantic_operation_count": len(semantic_operations),
        "semantic_access_count": len(semantic_accesses),
        "source_phase_count": len(source_phases),
        "work_accounting_digest": _canonical_digest(accounting),
        "work_multiplicity_digest": observation["source_work_multiplicity_digest"],
        "operation_cost_digest": (
            observation["native_operation_cost_digest"]
            if contextual_cost
            else observation["operation_cost_digest"]
        ),
        "memory_cost_digest": (
            observation["native_memory_cost_digest"]
            if contextual_cost
            else observation["memory_cost_digest"]
        ),
        "official_binding_count": binding_count,
        "dtype_normalization_count": normalization_count,
        "low_confidence_normalization_count": low_confidence_count,
        "topology_fact_count": len(expected_topology),
        "topology_digest": plan["topology_digest"],
        "region_multiplicity_digest": plan["multiplicity_digest"],
        "effective_region_multiplicity_digest": region["multiplicity_digest"],
        "effective_execution_plan_digest": observation[
            "native_execution_plan_digest"
        ],
        "proved_excluded_phase_count": len(excluded_phases),
        "submitted_timing_count": len(timings),
        "submitted_timing_digest": _canonical_digest(timings),
        "scenario_count": len(scenario_results),
        "persistent_policy": plan["persistent_policy"],
        "cost_closure_mode": (
            "persistent_contextual" if contextual_cost else "single_context"
        ),
    }


def _row(observation: dict[str, Any]) -> dict[str, Any]:
    result = {
        key: observation.get(key)
        for key in (
            "test_id",
            "kernel_class",
            "disposition",
            "entry_provider_status",
            "entry_candidate_count",
            "source_dag_status",
            "source_digest",
            "cost_probe_status",
            "native_status",
            "native_digest",
            "execution_kind",
            "periodic_projection",
            "latency_best_s",
            "latency_worst_s",
            "latency_scope",
            "native_assumptions",
            "failure_stage",
            "reason",
        )
    }
    if observation.get("disposition") == "latency_complete":
        result["closure"] = _validate_complete(observation)
        best = float(observation["latency_best_s"])
        worst = float(observation["latency_worst_s"])
        result["latency_lower_s"] = min(best, worst)
        result["latency_upper_s"] = max(best, worst)
    return result


def _reconciliation_index(document: dict[str, Any]) -> dict[str, str]:
    observed = [
        row
        for row in document.get("rows", [])
        if row.get("dispatch_status") == "observed"
    ]
    result = {
        row["kernel_class"]: row["representative"]["test_id"] for row in observed
    }
    _require(
        len(result) == len(observed) == 191,
        "reconciliation does not contain 191 unique observed kernel classes",
    )
    return result


def build_payload(
    paths: tuple[Path, ...],
    *,
    reconciliation_path: Path,
    adapter_base_revision: str,
    tileops_revision: str,
    tilesight_revision: str,
) -> dict[str, Any]:
    inputs = []
    observations: list[dict[str, Any]] = []
    source_identities: list[dict[str, Any]] = []
    for path in paths:
        document = json.loads(path.read_text(encoding="utf-8"))
        _require(
            document.get("pytest_exitstatus") == 0,
            f"{path}: pytest scan did not pass",
        )
        shard = document.get("profile_observations")
        _require(
            isinstance(shard, list)
            and len(shard) == document.get("profile_observation_count"),
            f"{path}: observation count is inconsistent",
        )
        observations.extend(shard)
        identity = document.get("source_identity")
        _require(isinstance(identity, dict), f"{path}: source identity is absent")
        source_identities.append(identity)
        inputs.append(
            {
                "name": path.name,
                "observation_count": len(shard),
                "pytest_exitstatus": 0,
                "sha256": _file_digest(path),
            }
        )

    identity_digests = {_canonical_digest(item) for item in source_identities}
    _require(
        len(identity_digests) == 1,
        "scan shards were not produced by the same source checkouts",
    )
    source_identity = source_identities[0]
    adapter_identity = source_identity.get("adapter") or {}
    tileops_identity = source_identity.get("tileops") or {}
    tilesight_identity = source_identity.get("tilesight") or {}
    local_adapter_identity = _source_tree_identity(
        REPO_ROOT / "src/tilesight_for_tilelang"
    )
    _require(
        adapter_identity.get("sha256") == local_adapter_identity["sha256"]
        and adapter_identity.get("python_file_count")
        == local_adapter_identity["python_file_count"],
        "scanned adapter source tree differs from the current source tree",
    )
    _require(
        str(adapter_identity.get("import_path", "")).replace("\\", "/").endswith(
            "/src/tilesight_for_tilelang/__init__.py"
        ),
        "scanner did not import the adapter from its declared source checkout",
    )
    _require(
        tileops_identity.get("revision") == tileops_revision
        and tileops_identity.get("tracked_clean") is True,
        "observed TileOps checkout identity differs from the requested revision",
    )
    _require(
        tilesight_identity.get("revision") == tilesight_revision
        and tilesight_identity.get("tracked_clean") is True,
        "observed TileSight checkout identity differs from the requested revision",
    )

    reconciliation = json.loads(reconciliation_path.read_text(encoding="utf-8"))
    _require(
        reconciliation.get("tileops_revision") == tileops_revision,
        "reconciliation TileOps revision differs from the requested revision",
    )
    expected = _reconciliation_index(reconciliation)
    actual = {
        item.get("kernel_class"): item.get("test_id") for item in observations
    }
    _require(
        len(actual) == len(observations),
        "source-only scan contains duplicate kernel classes",
    )
    _require(
        actual == expected,
        "scan identities or representative test IDs differ from reconciliation",
    )

    rows = sorted(
        (_row(item) for item in observations), key=lambda item: item["kernel_class"]
    )
    dispositions = Counter(item["disposition"] for item in rows)
    completed = [item for item in rows if item["disposition"] == "latency_complete"]
    unavailable = [item for item in rows if item["disposition"] == "entry_unavailable"]
    _require(
        len(completed) == 172 and len(unavailable) == 19,
        f"frozen closure mismatch: complete={len(completed)}, unavailable={len(unavailable)}",
    )
    _require(
        all(
            item["source_dag_status"] is None and item["native_status"] is None
            for item in unavailable
        ),
        "an unavailable entry entered source analysis",
    )
    execution_contract = {
        "cost_owner": "official TileSight H200 APIs",
        "cuda_artifacts_consumed": any(
            item.get("physical_overlay_present") is True for item in observations
        ),
        "device_execution": any(
            item.get("numeric_device_execution") is not False for item in observations
        ),
        "local_calibration_consumed": False,
        "scanner_policy": "stop_at_first_kernel_call_no_kernel_execution",
    }
    _require(
        not execution_contract["cuda_artifacts_consumed"]
        and not execution_contract["device_execution"],
        "source-only execution contract was violated",
    )

    return {
        "adapter_base_revision": adapter_base_revision,
        "tileops_revision": tileops_revision,
        "tilesight_revision": tilesight_revision,
        "source_identity": source_identity,
        "reconciliation": {
            "path": reconciliation_path.name,
            "sha256": _file_digest(reconciliation_path),
            "observed_identity_count": len(expected),
        },
        "scanner_sources": [
            {
                "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "sha256": _file_digest(path),
            }
            for path in SCANNER_PATHS
        ],
        "execution_contract": execution_contract,
        "inputs": inputs,
        "summary": {
            "representative_kernel_classes": len(rows),
            "source_accessible": len(completed),
            "source_dag_complete": sum(
                item["source_dag_status"] == "complete" for item in rows
            ),
            "latency_complete": len(completed),
            "entry_unavailable": len(unavailable),
            "scanner_exception": sum(
                item["disposition"] == "probe_exception" for item in rows
            ),
            "dispositions": dict(sorted(dispositions.items())),
            "execution_kinds": dict(
                sorted(Counter(item["execution_kind"] for item in completed).items())
            ),
            "generic_context_cost_probe": dict(
                sorted(Counter(item["cost_probe_status"] for item in completed).items())
            ),
            "closure": {
                "semantic_operations": sum(
                    item["closure"]["semantic_operation_count"] for item in completed
                ),
                "semantic_accesses": sum(
                    item["closure"]["semantic_access_count"] for item in completed
                ),
                "source_phases": sum(
                    item["closure"]["source_phase_count"] for item in completed
                ),
                "official_bindings": sum(
                    item["closure"]["official_binding_count"] for item in completed
                ),
                "topology_facts": sum(
                    item["closure"]["topology_fact_count"] for item in completed
                ),
                "submitted_timings": sum(
                    item["closure"]["submitted_timing_count"] for item in completed
                ),
            },
        },
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--reconciliation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter-base-revision", required=True)
    parser.add_argument("--tileops-revision", required=True)
    parser.add_argument("--tilesight-revision", required=True)
    args = parser.parse_args()
    payload = build_payload(
        tuple(args.input),
        reconciliation_path=args.reconciliation,
        adapter_base_revision=args.adapter_base_revision,
        tileops_revision=args.tileops_revision,
        tilesight_revision=args.tilesight_revision,
    )
    envelope = {"payload": payload, "payload_sha256": _canonical_digest(payload)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(envelope, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
