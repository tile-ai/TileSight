"""Machine-readable gate for Stage-2 lowering contracts."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import fields
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPO_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    arguments = _arguments()
    before = set(sys.modules)
    from tilesight_for_tilelang import lowering
    from tilesight_for_tilelang.dag_lowering_contract import RESULT_AXES
    from tilesight_for_tilelang.lowering import (
        LoweringRequestTemplate,
        ResultObservations,
        decode_lowering_contract,
        derive_result_state,
        encode_lowering_contract,
    )
    from tilesight_for_tilelang.lowering.contracts import (
        LaunchModelBinding,
        NativeExecutionBinding,
        ReadinessFacts,
        TileSightReadinessReport,
    )

    errors: list[str] = []
    required_exports = {
        "WorkEvidence",
        "ActorAssignment",
        "WorkComponentSelector",
        "ResourceOrderBinder",
        "LaunchModelBinding",
        "NativeExecutionBinding",
        "LoweringRequestTemplate",
        "TileSightReadinessReport",
        "MultiplicityLedger",
        "ResultDecision",
        "derive_result_state",
        "encode_lowering_contract",
    }
    missing_exports = sorted(required_exports - set(lowering.__all__))
    if missing_exports:
        errors.append(f"missing public lowering contracts: {missing_exports}")
    if "StructuralProjection" in lowering.__all__:
        errors.append("private StructuralProjection leaked through __all__")
    newly_loaded = set(sys.modules) - before
    external_runtime_imports = sorted(
        name
        for name in newly_loaded
        if name in {"tilelang", "tvm", "tilesight"}
        or name.startswith(("tilelang.", "tvm.", "tilesight."))
    )
    if external_runtime_imports:
        errors.append(
            f"public lowering import loaded external runtimes: {external_runtime_imports}"
        )

    expected_fields = {
        LaunchModelBinding: {
            "name",
            "work_grid",
            "physical_grid",
            "threads",
            "cluster",
            "residency",
            "scheduler",
            "swizzle",
            "provenance",
        },
        NativeExecutionBinding: {
            "ii_mode",
            "unroll_threshold",
            "max_inline_iterations",
            "max_finite_iterations",
            "cost_source",
            "launch_name",
            "launch_topology",
            "multi_cta_policy",
            "resident_schedule",
            "resident_ctas_per_sm",
            "boundary_policy",
            "wave_policy",
            "liveness_policy",
            "small_tile",
            "kernel_launch_s",
            "host_dispatch_s",
            "reject_proven_infeasible",
            "provenance",
        },
        TileSightReadinessReport: {
            "request_id",
            "readiness",
            "request_template",
            "requested_scope",
            "selected_region_ids",
            "static_assembly_status",
            "official_probe_status",
            "calibration_requirements",
            "non_executable_summary",
            "probe_receipt",
            "static_closure_receipt",
            "evidence",
            "blockers",
        },
    }
    for owner, expected in expected_fields.items():
        observed = {item.name for item in fields(owner)}
        if observed != expected:
            errors.append(
                f"{owner.__name__} fields drifted: "
                f"missing={sorted(expected - observed)}, extra={sorted(observed - expected)}"
            )

    request = LoweringRequestTemplate(
        request_id="stage2.codec.periodic",
        scope="periodic_dag",
        parameter_bindings=(("k", 32),),
        periodic_region_ids=("region.k",),
    )
    if decode_lowering_contract(encode_lowering_contract(request)) != request:
        errors.append("request codec round-trip changed the contract")

    axes = tuple(RESULT_AXES)
    state_count = 0
    internal_scope_rejections = 0
    complete_without_artifact = 0
    for scope in ("periodic_dag", "full_native"):
        for values in itertools.product(*(RESULT_AXES[axis] for axis in axes)):
            decision = derive_result_state(
                ResultObservations(
                    request_scope=scope,
                    **{
                        f"{axis}_statuses": (value,)
                        for axis, value in zip(axes, values)
                    },
                )
            )
            state_count += 1
            internal_scope_rejections += (
                decision.error_code == "INTERNAL_INVARIANT_VIOLATION"
            )
            complete_without_artifact += (
                decision.overall_status == "complete"
                and decision.artifact_kind == "none"
            )
    if state_count != 18_000:
        errors.append(
            f"state function covered {state_count}, expected 18000 combinations"
        )
    if complete_without_artifact:
        errors.append(
            f"{complete_without_artifact} complete states lack an executable artifact"
        )

    static_flags = tuple(
        item.name
        for item in fields(ReadinessFacts)
        if item.name.endswith("_complete") or item.name == "production_timing_absent"
    )
    if (
        "calibration_payloads_complete" not in static_flags
        or "timing_complete" not in static_flags
    ):
        errors.append("readiness mutation surface lost cost-only fields")

    result = {
        "schema_version": "dag-lowering-stage2-contract-gate/v1",
        "status": "pass" if not errors else "fail",
        "errors": errors,
        "observations": {
            "public_exports": sorted(required_exports),
            "external_runtime_imports": external_runtime_imports,
            "state_combinations": state_count,
            "internal_scope_rejections": internal_scope_rejections,
            "complete_without_artifact": complete_without_artifact,
            "readiness_boolean_fields": static_flags,
            "private_projection_serializable": False,
        },
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
