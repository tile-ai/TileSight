"""Validate Stage-3 cost-free topology on the five pinned anchors."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import fields
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _resolve_symbol(name: str) -> Any:
    import importlib

    module_name, symbol_name = name.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), symbol_name)


def _primfunc(value: Any) -> Any:
    import tvm
    import tvm.tirx

    if isinstance(value, tvm.tirx.PrimFunc):
        return value
    if isinstance(value, tvm.ir.IRModule):
        functions = tuple(
            function
            for function in value.functions.values()
            if isinstance(function, tvm.tirx.PrimFunc)
        )
        if len(functions) == 1:
            return functions[0]
    raise TypeError("Stage-3 anchor must resolve to exactly one PrimFunc")


def _root_phase_ids(projection: Any, root_id: str) -> tuple[str, ...]:
    regions = {item.region_id: item for item in projection.regions}
    phases = set(projection.phase_ids)
    result: list[str] = []

    def visit(item_id: str) -> None:
        if item_id in phases:
            result.append(item_id)
            return
        for child_id in regions[item_id].child_ids:
            visit(child_id)

    visit(root_id)
    return tuple(result)


def _observe(projection: Any) -> dict[str, Any]:
    return {
        "status": projection.status,
        "phase_count": len(projection.phases),
        "phase_roles": [item.phase_role for item in projection.phases],
        "region_count": len(projection.regions),
        "dependency_counts": dict(
            sorted(Counter(item.kind for item in projection.dependencies).items())
        ),
        "carry_count": len(projection.carries),
        "pipeline_buffers": [
            {
                "pipeline_id": item.pipeline_id,
                "capacity": item.capacity,
                "slot_buffer_fact_ids": list(item.slot_buffer_fact_ids),
                "acquire_phase_id": item.acquire_phase_id,
                "release_phase_id": item.release_phase_id,
                "release_candidate_phase_ids": list(item.release_candidate_phase_ids),
                "release_policy": item.release_policy,
            }
            for item in projection.pipeline_buffers
        ],
        "periodic_descriptors": [
            {
                "descriptor_id": item.descriptor_id,
                "region_id": item.region_id,
                "source_loop_ids": list(item.source_loop_ids),
                "phase_count": len(item.phase_ids),
                "actor_roles": list(item.actor_roles),
                "iteration_semantics": item.iteration_semantics,
                "occurrence_multiplicity": item.occurrence_multiplicity,
            }
            for item in projection.periodic_descriptors
        ],
        "native_root_region_ids": list(projection.native_root_region_ids),
        "branch_resolution_counts": dict(
            sorted(
                Counter(item.policy for item in projection.branch_resolutions).items()
            )
        ),
        "slot_families": [
            {
                "family_id": item.family_id,
                "slot_buffer_fact_ids": list(item.slot_buffer_fact_ids),
                "capacity": item.capacity,
            }
            for item in projection.slot_families
        ],
        "persistent_partitions": [
            {
                "partition_id": item.partition_id,
                "assignment_count": item.assignment_count,
                "sub_work_items_per_assignment": item.sub_work_items_per_assignment,
                "work_class_values": list(item.work_class_values),
                "class_multiplicities": list(item.class_multiplicities),
            }
            for item in projection.persistent_partitions
        ],
        "persistent_work_unit_classes": [
            {
                "class_id": item.class_id,
                "class_index": item.class_index,
                "loop_range": item.loop_range,
                "outer_assignment_multiplicity": item.outer_assignment_multiplicity,
                "first_iteration_count": item.first_iteration_count,
                "steady_middle_count": item.steady_middle_count,
                "last_iteration_count": item.last_iteration_count,
                "drain_finalize_count": item.drain_finalize_count,
                "first_region_id": item.first_region_id,
                "middle_region_id": item.middle_region_id,
                "last_region_id": item.last_region_id,
                "finalize_region_id": item.finalize_region_id,
            }
            for item in projection.persistent_work_unit_classes
        ],
        "diagnostics": [
            {
                "code": item.code,
                "boundary": item.boundary,
                "severity": item.severity,
            }
            for item in projection.diagnostics
        ],
    }


def main() -> int:
    arguments = _arguments()
    manifest = json.loads(arguments.manifest.read_text(encoding="utf-8"))

    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.lowering._projection import PhaseProjection
    from tilesight_for_tilelang.lowering.topology import SemanticStructuralDeriver

    errors: list[str] = []
    observations: list[dict[str, Any]] = []
    for case in manifest["cases"]:
        case_id = case["case_id"]
        try:
            builder = _resolve_symbol(case["factory_symbol"])(
                *case["factory_args"], **case["factory_kwargs"]
            )
            prim_func = _primfunc(builder.get_tir(**case["get_tir_kwargs"]))
            _snapshot, _census, bundle = analyze_semantic_primfunc_vnext(
                prim_func,
                kernel_id=case_id,
                target_arch=manifest["environment"]["target_arch"],
                specialization=case["get_tir_kwargs"],
            )
            projection = SemanticStructuralDeriver().derive(semantic=bundle.semantic)
            projected_operations = tuple(
                operation_id
                for phase in projection.phases
                for operation_id in phase.operation_ids
            )
            semantic_operations = tuple(item.id for item in bundle.semantic.operations)
            if Counter(projected_operations) != Counter(semantic_operations):
                errors.append(f"{case_id}: phase/operation conservation failed")
            if len(projected_operations) != len(set(projected_operations)):
                errors.append(f"{case_id}: an operation belongs to multiple phases")
            known_phases = set(projection.phase_ids)
            if any(
                {item.source_phase_id, item.target_phase_id} - known_phases
                for item in (*projection.dependencies, *projection.carries)
            ):
                errors.append(f"{case_id}: dependency/carry endpoint is foreign")
            if any(
                item.source_event != "done" or item.target_event != "start"
                for item in projection.dependencies
            ):
                errors.append(f"{case_id}: event contract is not done-to-start")
            if projection.status == "complete" and any(
                item.policy == "unresolved" for item in projection.branch_resolutions
            ):
                errors.append(f"{case_id}: complete topology has unresolved branches")
            if any(
                {
                    item.acquire_phase_id,
                    *item.release_candidate_phase_ids,
                    *((item.release_phase_id,) if item.release_phase_id else ()),
                }
                - known_phases
                or item.capacity <= 0
                or len(item.slot_buffer_fact_ids) > item.capacity
                for item in projection.pipeline_buffers
            ):
                errors.append(f"{case_id}: pipeline contract failed")

            if case_id == "gemm_1024_fp16":
                expected_periodic = case["periodic_selection"]["region_id"]
                if projection.status != "complete":
                    errors.append(f"{case_id}: topology is not complete")
                if tuple(
                    item.region_id for item in projection.periodic_descriptors
                ) != (expected_periodic,):
                    errors.append(f"{case_id}: GEMM periodic region differs")
                if projection.periodic_descriptors[0].iteration_semantics != 32:
                    errors.append(f"{case_id}: GEMM K-loop is not 32 iterations")
                root = case["native_selection"]["root_region_id"]
                if projection.native_root_region_ids != (root,):
                    errors.append(f"{case_id}: GEMM native root differs")
                if Counter(_root_phase_ids(projection, root)) != Counter(
                    projection.phase_ids
                ):
                    errors.append(f"{case_id}: GEMM native root coverage failed")
                if sorted(item.capacity for item in projection.pipeline_buffers) != [
                    3,
                    3,
                ]:
                    errors.append(f"{case_id}: GEMM pipeline capacities differ")
            elif case_id == "attention_persistent_b1_h32_s2048_d128_fp16":
                selection = case["periodic_selection"]
                classes = projection.persistent_work_unit_classes
                if projection.status != "complete":
                    errors.append(f"{case_id}: topology is not complete")
                if len(classes) != selection["expected_work_unit_class_count"]:
                    errors.append(f"{case_id}: work-unit class count differs")
                if (
                    len(projection.periodic_descriptors)
                    != selection["expected_periodic_candidate_count"]
                ):
                    errors.append(f"{case_id}: periodic descriptor count differs")
                if [
                    item.region_id for item in projection.periodic_descriptors
                ] != selection["region_ids"]:
                    errors.append(f"{case_id}: selected periodic IDs differ")
                contract = selection["class_contract"]
                if (
                    sum(item.outer_assignment_multiplicity for item in classes)
                    != contract["sub_work_items"]
                ):
                    errors.append(f"{case_id}: class partition is not exhaustive")
                if any(
                    item.loop_range != item.class_index + 1
                    or item.steady_middle_count != max(item.loop_range - 2, 0)
                    or item.last_iteration_count != (0 if item.loop_range == 1 else 1)
                    or item.drain_finalize_count != 1
                    for item in classes
                ):
                    errors.append(f"{case_id}: boundary multiplicity differs")
                if projection.native_root_region_ids:
                    errors.append(
                        f"{case_id}: persistent full-native root was invented"
                    )
                if sorted(item.capacity for item in projection.pipeline_buffers) != [
                    2,
                    2,
                ]:
                    errors.append(f"{case_id}: K/V double-buffer contract differs")
                if len(projection.persistent_partitions) != 1:
                    errors.append(f"{case_id}: persistent partition proof is missing")
                else:
                    partition = projection.persistent_partitions[0]
                    if (
                        partition.assignment_count != 256
                        or partition.sub_work_items_per_assignment != 2
                        or partition.work_class_values != tuple(range(1, 17))
                        or partition.class_multiplicities != (32,) * 16
                    ):
                        errors.append(
                            f"{case_id}: executable persistent partition differs"
                        )
                if len(projection.slot_families) != 2 or any(
                    item.capacity != 2 for item in projection.slot_families
                ):
                    errors.append(f"{case_id}: exact slot-family proof differs")
                if any(
                    item.release_policy != "deferred_common_resource_order"
                    or item.release_phase_id is not None
                    or len(item.release_candidate_phase_ids) != 2
                    or item.release_requirement is None
                    or item.release_requirement.candidate_phase_ids
                    != item.release_candidate_phase_ids
                    or item.release_requirement.required_work_family != "contraction"
                    or item.release_requirement.resolution_policy
                    != "last_on_common_resource"
                    for item in projection.pipeline_buffers
                ):
                    errors.append(
                        f"{case_id}: multi-consumer completion frontier differs"
                    )
            elif case_id in {
                "reduce_sum_4096x1024_fp16",
                "conv2d_1x1_n1_c128_h64_w64_o256_fp16",
            }:
                root = case["native_selection"]["root_region_id"]
                if projection.status != "complete" or projection.periodic_descriptors:
                    errors.append(f"{case_id}: trip-count-one native policy failed")
                if projection.native_root_region_ids != (root,):
                    errors.append(f"{case_id}: native root differs")
                occurrences = _root_phase_ids(projection, root)
                if Counter(occurrences) != Counter(projection.phase_ids) or len(
                    occurrences
                ) != len(set(occurrences)):
                    errors.append(f"{case_id}: native root exact coverage failed")
            elif case_id == "fft_c2c_batch1024_n1024_complex64":
                if projection.status != "partial":
                    errors.append(f"{case_id}: FFT topology must remain partial")
                if projection.periodic_descriptors or projection.native_root_region_ids:
                    errors.append(f"{case_id}: FFT emitted an illegal model region")
                if {item.code for item in projection.diagnostics} != {
                    "DAG_FFT_MULTILAUNCH_TOPOLOGY_UNREGISTERED"
                }:
                    errors.append(f"{case_id}: FFT diagnostic differs")

            observation = _observe(projection)
            observation["case_id"] = case_id
            observations.append(observation)
        except Exception as error:  # noqa: BLE001 - executable gate boundary
            errors.append(f"{case_id}: {type(error).__name__}: {error}")

    if "timing" in {item.name for item in fields(PhaseProjection)}:
        errors.append("production PhaseProjection unexpectedly owns Timing")
    result = {
        "schema_version": "dag-lowering-stage3-topology-gate/v1",
        "status": "pass" if not errors else "fail",
        "observations": observations,
        "errors": errors,
    }
    text = json.dumps(result, indent=2, sort_keys=True)
    if arguments.output is not None:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(text, encoding="utf-8")
    print(text)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
