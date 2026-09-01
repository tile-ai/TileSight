"""Profile discovered TileOps kernels without invoking their owning Op.forward."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

from experiments.reproducers.inspect_tileops_kernel_enumeration import (
    build_kernel_scan_fixtures,
)
from tilesight_for_tilelang import profile_tilelang_kernel
from tilesight_for_tilelang.contracts import content_digest
from tilesight_for_tilelang.report_validation import require_valid_report


def _json_value(value):
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _extern_evidence(value, path="report.semantic_plan"):
    """Find concrete semantic evidence without interpreting source-level hints."""

    evidence = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            evidence.extend(_extern_evidence(item, f"{path}.{key}"))
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            evidence.extend(_extern_evidence(item, f"{path}[{index}]"))
    elif isinstance(value, str) and "call_extern" in value:
        evidence.append({"path": path, "value": value})
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--numeric", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--op", action="append", default=[])
    arguments = parser.parse_args()

    discovery_relations = []
    kernel_profiles = []
    infrastructure_errors = []
    discovered_count = 0
    profiled_count = 0
    complete_count = 0
    for fixture in build_kernel_scan_fixtures():
        op = fixture.op
        op_id = f"{type(op).__module__}.{type(op).__qualname__}"
        if arguments.op and op_id not in arguments.op:
            continue
        kernels = tuple(op.iter_kernels())
        discovered_profile_ids = []
        for kernel in kernels:
            discovered_count += 1
            kernel_class = f"{type(kernel).__module__}.{type(kernel).__qualname__}"
            builder = getattr(kernel, "kernel", None)
            specialization = dict(getattr(kernel, "config", {}) or {})
            specialization_digest = content_digest(specialization)
            candidate_id = f"{kernel_class}@{specialization_digest[:16]}"
            if builder is None or not callable(getattr(builder, "get_tir", None)):
                profile_id = f"unmaterialized:{candidate_id}"
                discovered_profile_ids.append(profile_id)
                kernel_profiles.append(
                    {
                        "kernel_profile_id": profile_id,
                        "kernel_candidate_id": candidate_id,
                        "kernel_class": kernel_class,
                        "fixture_id": fixture.fixture_id,
                        "workload_parameters": fixture.workload_parameters,
                        "specialization_digest": specialization_digest,
                        "disposition": "builder_unavailable",
                    }
                )
                continue
            try:
                structural_report = profile_tilelang_kernel(
                    builder,
                    gpu="h200",
                    ir_only=True,
                    specialization=specialization,
                    kernel_id=candidate_id,
                )
                require_valid_report(structural_report)
                concrete_extern_evidence = _extern_evidence(
                    structural_report.semantic_plan
                )
                if arguments.numeric and not concrete_extern_evidence:
                    report = profile_tilelang_kernel(
                        builder,
                        gpu="h200",
                        device=0,
                        ir_only=False,
                        specialization=specialization,
                        kernel_id=candidate_id,
                    )
                    require_valid_report(report)
                else:
                    report = structural_report
            except Exception as error:  # scan evidence, never a per-kernel hotfix trigger
                profile_id = f"profile-exception:{candidate_id}"
                discovered_profile_ids.append(profile_id)
                kernel_profiles.append(
                    {
                        "kernel_profile_id": profile_id,
                        "kernel_candidate_id": candidate_id,
                        "kernel_class": kernel_class,
                        "fixture_id": fixture.fixture_id,
                        "workload_parameters": fixture.workload_parameters,
                        "specialization": specialization,
                        "specialization_digest": specialization_digest,
                        "disposition": "profile_exception",
                        "exception_type": type(error).__name__,
                        "exception_message": str(error),
                    }
                )
                continue
            profiled_count += 1
            tir_structural_hash = (
                None
                if report.analysis_provenance is None
                else report.analysis_provenance.entry_hash
            )
            if tir_structural_hash is None:
                infrastructure_errors.append(
                    f"{candidate_id}: valid report missing TIR structural hash"
                )
                profile_id = f"missing-tir:{candidate_id}"
            else:
                profile_id = "kernel:" + content_digest(
                    {
                        "kernel_class": kernel_class,
                        "specialization_digest": specialization_digest,
                        "tir_structural_hash": tir_structural_hash,
                    }
                )
            discovered_profile_ids.append(profile_id)
            if report.overall_status == "complete":
                complete_count += 1
            kernel_profiles.append(
                {
                    "kernel_profile_id": profile_id,
                    "kernel_candidate_id": candidate_id,
                    "kernel_class": kernel_class,
                    "fixture_id": fixture.fixture_id,
                    "workload_parameters": fixture.workload_parameters,
                    "specialization": specialization,
                    "specialization_digest": specialization_digest,
                    "disposition": (
                        "excluded_call_extern"
                        if concrete_extern_evidence
                        else "profiled"
                    ),
                    "concrete_extern_evidence": concrete_extern_evidence,
                    "overall_status": report.overall_status,
                    "tir_structural_hash": tir_structural_hash,
                    "numeric_requests": [
                        {
                            "request_id": item.request_id,
                            "request_scope": item.request_scope,
                            "numeric_scope": item.numeric_scope,
                            "overall_status": item.overall_status,
                            "executable_scope": item.executable_scope,
                            "error_code": item.error_code,
                            "phase_cost_count": item.phase_cost_count,
                            "context_count": item.context_count,
                            "profile_ids": list(item.profile_ids),
                            "periodic": [
                                {
                                    "region_id": estimate.region_id,
                                    "selected_ii_s": estimate.selected_ii_s,
                                    "best_ii_s": estimate.best_ii_s,
                                    "worst_ii_s": estimate.worst_ii_s,
                                    "resource_ii_s": estimate.resource_ii_s,
                                    "recurrence_ii_s": estimate.recurrence_ii_s,
                                    "credit_ii_s": estimate.credit_ii_s,
                                    "search_complete": estimate.search_complete,
                                    "endpoint_scope": estimate.endpoint_scope,
                                }
                                for estimate in item.periodic
                            ],
                            "native": (
                                None
                                if item.native is None
                                else {
                                    "kernel_body_s": item.native.kernel_body_s,
                                    "total_s": item.native.total_s,
                                    "per_work_unit_s": item.native.per_work_unit_s,
                                    "resident_ctas_per_sm": item.native.resident_ctas_per_sm,
                                    "effective_resident_ctas_per_sm": item.native.effective_resident_ctas_per_sm,
                                    "waves": item.native.waves,
                                }
                            ),
                        }
                        for item in report.numeric_results
                    ],
                    "readiness": _json_value(report.readiness),
                    "stages": [
                        {
                            "stage": item.stage,
                            "status": item.status,
                            "diagnostics": [
                                {
                                    "code": diagnostic.code,
                                    "message": diagnostic.message,
                                    "boundary": diagnostic.boundary,
                                }
                                for diagnostic in item.diagnostics
                            ],
                        }
                        for item in report.stages
                    ],
                }
            )
        discovery_relations.append(
            {
                "discovery_container_id": op_id,
                "fixture_id": fixture.fixture_id,
                "workload_parameters": fixture.workload_parameters,
                "kernel_profile_ids": discovered_profile_ids,
            }
        )
    payload = {
        "schema_version": "tileops-kernel-profile-coverage/v1",
        "discovery_boundary": "explicit fixture metadata -> private kernel selection -> Op.iter_kernels; Op.forward not called",
        "profile_unit": "kernel",
        "discovery_container_count": len(discovery_relations),
        "discovered_kernel_count": discovered_count,
        "profiled_kernel_count": profiled_count,
        "complete_kernel_count": complete_count,
        "kernel_profiles": kernel_profiles,
        "discovery_relations": discovery_relations,
        "scan_policy": "observation_only_no_production_hotfix",
        "infrastructure_errors": infrastructure_errors,
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 1 if infrastructure_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
