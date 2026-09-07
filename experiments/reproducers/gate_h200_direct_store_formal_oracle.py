"""Run one fresh TileLang direct-store kernel through the formal TileSight path."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--grid-ctas", type=int, default=263)
    parser.add_argument("--threads", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--shared-bytes", type=int, default=110_592)
    return parser.parse_args()


def _builder():
    import tilelang
    import tilelang.language as T

    @tilelang.jit(out_idx=[0])
    def kernel(
        grid_arg: int,
        threads_arg: int,
        rounds_arg: int,
        shared_bytes_arg: int,
    ):
        @T.prim_func
        def main(
            output: T.Tensor(
                (grid_arg * threads_arg * rounds_arg,),
                T.float32,
            )
        ):
            with T.Kernel(grid_arg, threads=threads_arg) as bx:
                scratch = T.alloc_shared((shared_bytes_arg,), T.uint8)
                tx = T.get_thread_binding(0)
                scratch[tx] = T.cast(tx, T.uint8)
                for access_round, lane in T.Parallel(rounds_arg, threads_arg):
                    output[
                        (bx * rounds_arg + access_round) * threads_arg + lane
                    ] = T.cast(access_round + lane, T.float32)

        return main

    return kernel


def main() -> int:
    arguments = _arguments()
    import torch
    from tilesight.arch import H200_SXM

    from experiments.reproducers.gate_vnext_phase2_physical import (
        _compiled_kernel_name,
    )
    from tilesight_for_tilelang.api import analyze_semantic_primfunc_vnext
    from tilesight_for_tilelang.compiler import TileLangCompiler
    from tilesight_for_tilelang.lowering import (
        WorkCostEnvironment,
        build_stage6_lowering_results,
        default_work_cost_profile_path,
        load_work_cost_profile,
    )
    from tilesight_for_tilelang.physical_overlay import (
        CompiledResourceOccupancyInput,
        PhysicalArtifactInputs,
        build_physical_overlay,
    )
    from tilesight_for_tilelang.schedule_resolver import resolve_schedule

    torch.cuda.set_device(arguments.device)
    specialization = {
        "grid_arg": arguments.grid_ctas,
        "threads_arg": arguments.threads,
        "rounds_arg": arguments.rounds,
        "shared_bytes_arg": arguments.shared_bytes,
    }
    builder = _builder()
    prim_func = builder.get_tir(**specialization)
    _snapshot, _census, semantic = analyze_semantic_primfunc_vnext(
        prim_func,
        kernel_id="gate.h200.direct-store.formal-oracle",
        target_arch="sm_90a",
        specialization=specialization,
    )
    compilation = TileLangCompiler(cache_dir=None).compile(
        prim_func,
        target_arch="sm_90a",
        artifact_dir=arguments.artifact_dir,
    )
    if compilation.artifact is None or compilation.runtime_kernel is None:
        raise RuntimeError(
            "fresh compilation failed: "
            + "; ".join(item.message for item in compilation.diagnostics)
        )
    if compilation.artifact.cache_hit:
        raise RuntimeError("formal direct-store gate unexpectedly used a cache")
    physical = build_physical_overlay(
        semantic,
        PhysicalArtifactInputs(
            compilation.artifact,
            kernel_name=_compiled_kernel_name(
                compilation.artifact.generated_device_source
            ),
            compiled_resource_occupancy=CompiledResourceOccupancyInput(
                gpu_profile="h200",
                max_threads_per_sm=2048,
                max_ctas_per_sm=32,
                registers_per_sm=65_536,
                shared_memory_bytes_per_sm=227_328,
            ),
        ),
    )
    bundle = resolve_schedule(physical)
    from tilesight_for_tilelang.lowering.assembler import (
        _build_direct_access_cost_provider,
        _cache_augmented_prepared_with_outcome,
        _prepare,
        _request_templates,
    )
    from tilesight_for_tilelang.lowering.components import (
        builtin_work_component_registry,
    )

    prepared = _prepare(
        bundle,
        parameter_bindings=(),
        registry=builtin_work_component_registry(),
    )
    native_request = next(
        item for item in _request_templates(prepared) if item.scope == "full_native"
    )
    augmented, cache_provider, cache_outcome = (
        _cache_augmented_prepared_with_outcome(
            prepared,
            native_request,
            arch=H200_SXM().set_to_microbench(),
            tilesight_revision="c8be8db3e0230cb739effeae01fc65a5fd981561",
        )
    )
    direct_provider = _build_direct_access_cost_provider(
        augmented,
        native_request,
        cache_provider,
    )
    binding_audit = {
        "cache_status": cache_outcome.status,
        "launch_residency": native_request.launch_binding.residency,
        "operation_streams": {
            operation_id: {
                "status": projection.status,
                "streams": [
                    {
                        "type": type(stream).__name__,
                        "direction": stream.direction,
                        "reason_code": getattr(stream, "reason_code", None),
                        "total_logical_bytes": getattr(
                            stream, "total_logical_bytes", None
                        ),
                        "participating_threads": getattr(
                            stream, "participating_threads", None
                        ),
                        "semantic_access_bytes": getattr(
                            stream, "semantic_access_bytes", None
                        ),
                        "max_accesses_per_thread": getattr(
                            stream, "max_accesses_per_thread", None
                        ),
                    }
                    for stream in projection.streams
                ],
            }
            for operation_id, projection in augmented.operation_access_streams.items()
        },
        "phases": [
            {
                "phase_id": phase.phase_id,
                "operation_ids": list(phase.operation_ids),
            }
            for phase in augmented.topology.phases
        ],
        "cache_demands": (
            []
            if cache_provider is None
            else [
                {
                    "phase_id": item.phase_id,
                    "resources": list(item.resource_bytes_per_occurrence),
                }
                for item in cache_provider.demands
            ]
        ),
        "direct_binding_phase_ids": (
            []
            if direct_provider is None
            else [item.phase_id for item in direct_provider.bindings]
        ),
    }
    profile = load_work_cost_profile(default_work_cost_profile_path())
    environment = WorkCostEnvironment(
        target_arch="sm_90a",
        gpu_name="NVIDIA H200",
        sm_clock_mhz=1500,
        clock_lock_state="locked",
        physical_sm_count=132,
        tilelang_version="0.1.12",
    )
    analysis, readiness, suite = build_stage6_lowering_results(
        bundle,
        case_id="gate.h200.direct-store.formal-oracle",
        profile=profile,
        environment=environment,
        arch=H200_SXM().set_to_microbench(),
    )
    native = suite.results.get("native.full_kernel")
    if native is None or native.overall_status != "complete":
        raise RuntimeError(
            "formal direct-store lowering did not complete: "
            + "; ".join(item.message for item in (native or readiness).diagnostics)
        )
    direct = tuple(
        item.evidence
        for item in native.cost_resolutions
        if item.evidence is not None
        and item.evidence.calibration_id == "tilelang.phase-cost.compose.max.v2"
    )
    if not direct:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(
            json.dumps(binding_audit, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        raise RuntimeError(
            "formal TileSight call did not consume direct-store v4; "
            f"audit={arguments.output}"
        )
    artifact = native.artifact
    result = {
        "status": "complete",
        "fresh_compilation": True,
        "semantic_status": analysis.semantic_status,
        "work_status": analysis.work_status,
        "topology_status": analysis.topology_status,
        "direct_phase_count": len(direct),
        "direct_phase_ids": [item.phase_id for item in direct],
        "direct_phase_latency_s": [item.latency_s for item in direct],
        "direct_supporting_calibration_ids": [
            list(item.supporting_calibration_ids) for item in direct
        ],
        "kernel_body_s": artifact.kernel_body_s,
        "resident_ctas_per_sm": artifact.resident_ctas_per_sm,
        "effective_resident_ctas_per_sm": (
            artifact.effective_resident_ctas_per_sm
        ),
        "waves": artifact.waves,
        "source_hash": compilation.artifact.source_hash,
        "binary_hash": compilation.artifact.binary_hash,
        "facts_digest": bundle.facts_digest,
        "specialization": specialization,
        "binding_audit": binding_audit,
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
