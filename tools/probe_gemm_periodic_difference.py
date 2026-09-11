"""Read-only GEMM DAG comparison; counterfactual costs never enter production.

Rebuild TileOps FP16 NT to remove dtype/transpose confounds, then replay the
frozen example PeriodicDAG through official TileSight with isolated changes.
"""

import argparse
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example-results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reuse-profile", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    example = next(
        row["profile"]
        for row in json.loads(args.example_results.read_text())
        if row["case"] == "gemm"
    )
    from tilesight_for_tilelang.backends.tilesight_h200.capabilities import (
        load_official_tilesight,
    )

    params = dict(
        m=8192,
        n=8192,
        k=8192,
        trans_a=False,
        trans_b=True,
        block_m=128,
        block_n=128,
        block_k=64,
        num_stages=3,
    )
    if args.reuse_profile:
        payload = json.loads(
            (args.reuse_profile / "tileops-fp16-nt.profile.json").read_text()
        )
        tir = (args.reuse_profile / "tileops-fp16-nt.tir.txt").read_text()
        digest = hashlib.sha256(tir.encode()).hexdigest()
    else:
        payload, digest = build_profile(args, params)
    run_comparison(args, example, payload, digest, load_official_tilesight)


def build_profile(args, params):
    from tilelang.jit import JITImpl
    from tileops.kernels.gemm import _gemm_kernel
    from tilesight_for_tilelang.source_profile import profile_source_primfunc

    with patch.object(
        JITImpl, "compile", side_effect=AssertionError("compilation forbidden")
    ):
        prim = _gemm_kernel(
            8192, 8192, 8192, False, True, "float16", traced=False
        ).get_tir(block_m=128, block_n=128, block_k=64, num_stages=3)
        tir = prim.script()
        digest = hashlib.sha256(tir.encode()).hexdigest()
        expected = "942ed47f4712589fdf8e26c50909482b8abf2755eec11750ffcbb86037bd6371"
        if expected not in {digest, hashlib.sha256(tir.strip().encode()).hexdigest()}:
            raise ValueError(
                "TileOps FP16 NT differs from frozen case 137d960a69ab53c9"
            )
        (args.output / "tileops-fp16-nt.tir.txt").write_text(tir)
        profile = profile_source_primfunc(
            prim,
            kernel_id="tileops.kernels.gemm.GemmKernel",
            model_parameters=params,
            specialization=params,
        )
    payload = profile.payload()
    (args.output / "tileops-fp16-nt.profile.json").write_text(
        json.dumps(payload, indent=2)
    )
    return payload, digest


def run_comparison(args, example, payload, digest, load_official_tilesight):
    if payload["status"] != "complete":
        raise ValueError("FP16 NT profile incomplete")
    loop = example["tilesight_periodic"]["loops"][0]
    loaded = load_official_tilesight()
    periodic = loaded.modules["tilesight.fused_op_pipeline_wave.periodic_schedule"]
    dag = periodic.PeriodicDAG(
        phases=tuple(
            periodic.Phase(
                p["phase_id"],
                p["latency_s"],
                tuple(
                    periodic.ResourceUse(
                        r["resource"], r["service_time_s"], r["offset_s"]
                    )
                    for r in p["resources"]
                ),
            )
            for p in loop["phases"]
        ),
        dependencies=tuple(
            periodic.Dependency(
                d["source_phase_id"],
                d["target_phase_id"],
                iteration_distance=d["iteration_distance"],
            )
            for d in loop["dependencies"]
        ),
        token_buffers=tuple(
            periodic.TokenBuffer(
                t["token_id"],
                t["producer_phase_id"],
                t["consumer_phase_id"],
                t["capacity"],
                acquire_offset=t["acquire_offset_s"],
                release_offset=t["release_offset_s"],
                minimum_residence=t["minimum_residence_s"],
            )
            for t in loop["token_buffers"]
        ),
    )
    if loop["resource_orders"]:
        raise ValueError("frozen example unexpectedly contains fixed orders")
    # Exact source identities of the frozen six-operation example, not routing rules.
    a_id = "phase:9a6b34138f8d88385487"
    mma_id = "phase:f9e60f9f9122e390f377"

    def without_a_ddr(p):
        return (
            replace(p, resources=tuple(r for r in p.resources if r.resource != "ddr"))
            if p.name == a_id
            else p
        )

    variants = [
        ("unchanged", dag),
        (
            "remove_A_ddr_service_only",
            replace(dag, phases=tuple(without_a_ddr(p) for p in dag.phases)),
        ),
        (
            "remove_MMA_recurrence_only",
            replace(
                dag,
                dependencies=tuple(
                    d
                    for d in dag.dependencies
                    if not (d.source == mma_id and d.target == mma_id)
                ),
            ),
        ),
    ]
    results = []
    for name, variant in variants:
        result = periodic.schedule_periodic_dag(variant, config=periodic.SearchConfig())
        if name == "unchanged" and not math.isclose(
            result.best.ii, loop["best_ii_s"], rel_tol=1e-10
        ):
            raise ValueError("unchanged DAG replay differs from frozen II")
        results.append(
            dict(
                variant=name,
                best_ii_ns=result.best.ii * 1e9,
                worst_ii_ns=result.worst.ii * 1e9,
                starts_ns={k: v * 1e9 for k, v in result.best.phase_starts.items()},
                resource_orders=dict(result.best.resource_orders),
                search_complete=result.search_complete,
            )
        )
    summary = dict(
        scope="diagnostic counterfactual; no production cost changes or new CUPTI",
        tileops_tir_sha256=digest,
        tileops_prediction_s=payload["results"]["kernel_body_latency"]["seconds"],
        tileops_loop=payload["tilesight_periodic"]["loops"][0],
        example_loop=loop,
        counterfactuals=results,
    )
    (args.output / "comparison.json").write_text(json.dumps(summary, indent=2))
    print(
        json.dumps(
            dict(
                tileops_prediction_s=summary["tileops_prediction_s"],
                counterfactuals=results,
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
