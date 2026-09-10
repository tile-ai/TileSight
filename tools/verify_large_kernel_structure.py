"""Inspect frozen TileOps test inputs through the source Work and periodic APIs.

Case construction belongs to this experiment only. All analysis uses the same
adapter entry points, without passing a kernel category to them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping
from dataclasses import asdict
from math import prod
from pathlib import Path


def construct(case):
    import torch

    p, config = case["parameters"], case["kernel_config"]
    if case["kernel_builder"].endswith(".GemmKernel"):
        from tileops.kernels.gemm import GemmKernel

        return GemmKernel(p["m"], p["n"], p["k"], torch.float16, config=config)
    if case["kernel_builder"].endswith(".GQAPrefillDenseFwdKernel"):
        from tileops.kernels.attention.gqa_dense_prefill import GQAPrefillDenseFwdKernel

        return GQAPrefillDenseFwdKernel(
            p["batch"],
            p["heads"],
            p["heads_kv"],
            p["q_len"],
            p["kv_len"],
            p["head_dim"],
            False,
            torch.float16,
            config=config,
        )
    if case["kernel_builder"].endswith(".AddFwdKernel"):
        from tileops.kernels.elementwise import AddFwdKernel

        return AddFwdKernel(
            (p["element_count"],), (p["element_count"],), torch.float16, config=config
        )
    raise ValueError(f"unconfigured experiment input: {case['case_id']}")


def inspect_case(case):
    from tilesight_for_tilelang._tileops.entry_provider import (
        SUPPORTED_TILEOPS_REVISION,
        TileOpsEntryProviderV1,
    )
    from tilesight_for_tilelang.backends.tilesight_h200.periodic import (
        schedule_source_dag,
    )
    from tilesight_for_tilelang.branch_partition import (
        infer_warp_specialized_partitions,
    )
    from tilesight_for_tilelang.source_dag import build_source_dag
    from tilesight_for_tilelang.source_regions import build_execution_region_plan
    from tilesight_for_tilelang.source_semantics import SourceSemanticIndex
    from tilesight_for_tilelang.source_work import project_source_work
    from tilesight_for_tilelang.vnext_codec import encode_analysis_plan_bundle

    kernel = construct(case)
    resolution = TileOpsEntryProviderV1(
        tileops_revision=SUPPORTED_TILEOPS_REVISION
    ).resolve(kernel)
    if resolution.status != "single":
        raise ValueError(f"entry: {resolution.status}: {resolution.diagnostics}")
    candidate = resolution.candidates[0]
    parameters = {
        key: value
        for key, value in vars(kernel).items()
        if type(value) in {int, bool, str}
    }
    parameters.update(kernel.config)
    parameters.update(candidate.builder_kwargs)
    source = build_source_dag(
        candidate.prim_func, kernel_id=case["case_id"], specialization=parameters
    )
    plan = build_execution_region_plan(source, parameter_bindings=parameters)
    work = project_source_work(
        source,
        parameter_bindings=parameters,
        finite_region_axis_ids=plan.finite_region_axis_ids,
    )
    semantic = source.bundle.semantic
    axes = {item.id: item for item in semantic.axes}
    operations = {item.id: item for item in semantic.operations}
    domains = {item.id: item for item in semantic.domains}
    index = SourceSemanticIndex(semantic)
    owners = {
        item.axis_fact_id: item.applied_multiplier_owner
        for item in work.multiplicity.entries
    }
    global_tensor_flops = 0
    global_read_bytes = 0
    global_write_bytes = 0
    rows = []
    for phase in work.phases:
        for interpreted in phase.operations:
            operation = operations[interpreted.operation_id]
            compute = interpreted.compute.value
            access = interpreted.access.value
            enclosing = index.ancestor_ids[operation.region_id]
            temporal_axes = [
                loop.axis_id
                for loop in semantic.loops
                if loop.region_id in enclosing
                and owners.get(loop.axis_id) in {"periodic_iteration", "finite_region"}
            ]
            multiplier = prod(axes[axis_id].extent for axis_id in temporal_axes)
            launch_multiplier = multiplier * prod(semantic.launch.grid)
            if compute is not None and operation.kind == "contraction":
                global_tensor_flops += compute.flops * launch_multiplier
            if access is not None:
                for mode, scope, _dtype, size in access.access_footprints:
                    if scope == "global":
                        if mode in {"read", "read_write"}:
                            global_read_bytes += size * launch_multiplier
                        if mode in {"write", "read_write"}:
                            global_write_bytes += size * launch_multiplier
            rows.append(
                {
                    "phase_id": phase.phase_id,
                    "operation_id": operation.id,
                    "region_id": operation.region_id,
                    "kind": operation.kind,
                    "compute": asdict(compute) if compute is not None else None,
                    "access": asdict(access) if access is not None else None,
                    "compute_status": interpreted.compute.status,
                    "access_status": interpreted.access.status,
                    "temporal_axis_ids": temporal_axes,
                    "temporal_multiplier": multiplier,
                }
            )
    periodic = schedule_source_dag(source, parameter_bindings=parameters)
    finite = []
    witness_checks = []
    for loop in periodic.loops:
        if loop.envelope is None:
            continue
        from tilesight.tilesight_new_api.native_executor import (
            _finite_periodic_boundary,
        )

        anchor = next(
            item.boundary_anchor_phase_id
            for item in source.graph.periodic_annotations
            if item.id == loop.annotation_id
        )
        for label, witness in (
            ("best", loop.envelope.best),
            ("worst", loop.envelope.worst),
        ):
            phase_latencies = {phase.name: phase.latency for phase in loop.dag.phases}
            tolerance = 1e-15 + 1e-9 * witness.ii
            dependency_ok = all(
                witness.phase_starts[edge.target]
                + edge.iteration_distance * witness.ii
                + tolerance
                >= witness.phase_starts[edge.source]
                + (
                    phase_latencies[edge.source]
                    if edge.min_delay is None
                    else edge.min_delay
                )
                for edge in loop.dag.dependencies
            )
            credit_ok = all(
                witness.phase_starts[token.acquire]
                + token.capacity * witness.ii
                + token.acquire_offset
                + tolerance
                >= witness.phase_starts[token.release]
                + (
                    phase_latencies[token.release]
                    if token.release_offset is None
                    else token.release_offset
                )
                for token in loop.dag.token_buffers
            )
            witness_checks.append(
                {
                    "witness": label,
                    "dependencies_satisfied": dependency_ok,
                    "credits_satisfied": credit_ok,
                }
            )
            try:
                boundary = _finite_periodic_boundary(
                    loop.dag, loop.iterations, witness, anchor
                )
                first = _finite_periodic_boundary(loop.dag, 1, witness, anchor)
                finite.append(
                    {
                        "annotation_id": loop.annotation_id,
                        "witness": label,
                        "boundary": asdict(boundary),
                        "first_iteration_s": first.makespan_s,
                    }
                )
            except ValueError as error:
                finite.append(
                    {
                        "annotation_id": loop.annotation_id,
                        "witness": label,
                        "error": str(error),
                    }
                )
    theory = case["theory"]
    expected_tensor = theory.get("tensor_flops", theory.get("qk_pv_tensor_flops", 0))
    expected_bytes = theory.get("total_logical_bytes", theory.get("logical_cta_bytes"))
    # The frozen attention traffic ledger omitted its explicit float32 LSE output.
    lse_bytes = 0
    if "qk_pv_tensor_flops" in theory:
        p = case["parameters"]
        lse_bytes = p["batch"] * p["heads"] * p["q_len"] * 4
    expected_bytes += lse_bytes
    checks = {
        "tensor_work_matches_theory": global_tensor_flops == expected_tensor,
        "global_traffic_matches_theory_including_lse": global_read_bytes
        + global_write_bytes
        == expected_bytes,
        "grid_matches_theory": prod(semantic.launch.grid) == theory["cta_count"],
        "parallel_axes_not_finite": not set(plan.finite_region_axis_ids).intersection(
            item.id for item in semantic.axes if item.kind in {"parallel", "vectorized"}
        ),
        "work_has_unique_operations": len(rows)
        == len({row["operation_id"] for row in rows}),
        "periodic_graph_assembled": periodic.status in {"complete", "not_applicable"},
        "returned_witnesses_satisfy_constraints": all(
            item["dependencies_satisfied"] and item["credits_satisfied"]
            for item in witness_checks
        ),
        "finite_boundary_computed": len(finite) == 2 * len(periodic.loops)
        and all("error" not in item for item in finite),
    }
    return {
        "case": case,
        "parameters": parameters,
        "assessment": asdict(source.assessment),
        "launch": asdict(semantic.launch),
        "cta_count": prod(semantic.launch.grid),
        "axes": [asdict(item) for item in axes.values()],
        "domains": [asdict(item) for item in domains.values()],
        "work": rows,
        "work_totals": {
            "tensor_flops": global_tensor_flops,
            "global_read_bytes": global_read_bytes,
            "global_write_bytes": global_write_bytes,
        },
        "accounting": [asdict(item) for item in work.accounting_dispositions],
        "condition_proofs": [
            {
                "control_id": control.id,
                "expression_id": control.condition_expr_id,
                "truth": index.condition_truth(
                    control.condition_expr_id, parameters, control.region_id
                ),
            }
            for control in semantic.controls
            if control.kind == "conditional_branch"
        ],
        "finite_witnesses": finite,
        "witness_checks": witness_checks,
        "checks": checks,
        "theory_lse_output_bytes_amendment": lse_bytes,
        "multiplicity": asdict(work.multiplicity),
        "execution_plan": asdict(plan),
        "warp_partitions": [
            asdict(item) for item in infer_warp_specialized_partitions(semantic)
        ],
        "periodic": periodic.payload(),
        "bundle": encode_analysis_plan_bundle(source.bundle),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case = next(
        item
        for item in json.loads(args.manifest.read_text())["cases"]
        if item["case_id"] == args.case
    )
    report = inspect_case(case)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def encode(value):
        if isinstance(value, Mapping):
            return dict(value)
        raise TypeError(f"unsupported report value: {type(value).__name__}")

    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True, default=encode) + "\n"
    )
    print(
        json.dumps(
            {
                "case": args.case,
                "tree": report["assessment"]["status"],
                "finite_axes": report["execution_plan"]["finite_region_axis_ids"],
                "periodic": report["periodic"]["status"],
                "loops": [
                    {
                        key: loop[key]
                        for key in (
                            "iterations",
                            "stages",
                            "best_ii_s",
                            "worst_ii_s",
                            "search_complete",
                            "reason",
                        )
                    }
                    for loop in report["periodic"]["loops"]
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
