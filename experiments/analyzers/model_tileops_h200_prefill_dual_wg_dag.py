"""Model the audited TileOps H200 prefill mainloop with TileSight new API.

The periodic unit is one source-code KV-loop window.  Each window issues
QK(i) and PV(i-1) for consumer WG0, hands the named-barrier token to WG1,
then repeats the same pair for WG1.  Softmax(i), output rescale, and the
probability cast retain their per-WG dependencies.  Timings for QK, PV, and
softmax come from locked-H200 CUPTI primitive calibration artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path, required=True)
    parser.add_argument("--qk-profile", type=Path, required=True)
    parser.add_argument("--pv-profile", type=Path, required=True)
    parser.add_argument("--softmax-latency-profile", type=Path, required=True)
    parser.add_argument("--softmax-service-profile", type=Path, required=True)
    parser.add_argument("--tma-profile", type=Path, required=True)
    parser.add_argument(
        "--gemm-model-report",
        type=Path,
        help=(
            "Optional locked-H200 GEMM model artifact containing sustained "
            "tensor service and its WGMMA instruction count."
        ),
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--tensor-service-ns-per-instruction",
        type=float,
        default=46.48875,
    )
    parser.add_argument("--rescale-latency-ns", type=float, default=25.716)
    parser.add_argument("--rescale-service-ns", type=float, default=25.716)
    parser.add_argument("--cast-latency-ns", type=float, default=0.0)
    parser.add_argument("--cast-service-ns", type=float, default=0.0)
    parser.add_argument("--search-strategy", default="auto")
    return parser.parse_args()


def _mount_tilesight(source_root: Path) -> None:
    source_root = source_root.resolve()
    if not (source_root / "tilesight" / "tilesight_new_api").is_dir():
        raise ValueError(
            f"{source_root} does not contain tilesight/tilesight_new_api"
        )
    sys.path.insert(0, str(source_root))


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _dependency_latency_s(profile: dict[str, Any]) -> float:
    body = profile.get("profile", profile)
    return float(
        body.get(
            "dependent_latency_s_per_iteration",
            profile.get("dependent_latency_s_per_iteration"),
        )
    )


def _orders(witness: Any) -> dict[str, list[str]]:
    return {
        str(resource): list(phases)
        for resource, phases in sorted(witness.resource_orders.items())
    }


def _build_and_schedule(args: argparse.Namespace) -> dict[str, Any]:
    from tilesight.fused_op_pipeline_wave.periodic_schedule import (
        SearchConfig,
        schedule_periodic_dag,
    )
    from tilesight.tilesight_new_api import Kernel, ResourceTiming, Timing, Work

    qk_profile = _load(args.qk_profile)
    pv_profile = _load(args.pv_profile)
    softmax_latency_profile = _load(args.softmax_latency_profile)
    softmax_service_profile = _load(args.softmax_service_profile)
    tma_profile = _load(args.tma_profile)

    qk_latency_s = _dependency_latency_s(qk_profile)
    pv_latency_s = _dependency_latency_s(pv_profile)
    softmax_latency_s = float(
        softmax_latency_profile["dependent_latency_s_per_iteration"]
    )
    softmax_service_s = float(
        softmax_service_profile["aggregate_service_ns_per_softmax_op"]
    ) * 1.0e-9
    wgmma_instructions = 8
    tensor_service_source = "explicit_cli_scalar"
    tensor_service_ns_per_instruction = args.tensor_service_ns_per_instruction
    if args.gemm_model_report is not None:
        gemm_report = _load(args.gemm_model_report)
        reference_bundle_ns = float(
            gemm_report["model"]["per_iteration_service_ns"]["tensor"]
        )
        reference_instruction_count = int(
            gemm_report["wgmma_workload_calibration"]["key"]
            ["instructions_per_iteration"]
        )
        tensor_service_ns_per_instruction = (
            reference_bundle_ns / reference_instruction_count
        )
        tensor_service_source = str(args.gemm_model_report)
    tensor_service_s = (
        tensor_service_ns_per_instruction * wgmma_instructions * 1.0e-9
    )

    # The existing locked-H200 stream sweep moves two 8 KiB requests in one
    # iteration.  Attention moves K and V tiles of 32 KiB each, so each load
    # consumes half of the linearly scaled 64 KiB service.
    tma_base = tma_profile["profiles"]["mixed"]["profile"]
    base_service_s = float(tma_base["steady_service_s_per_iteration"])
    base_total_bytes = (
        int(tma_base["key"]["bytes_per_request"])
        * int(tma_base["key"]["requests_per_iteration"])
    )
    attention_tile_bytes = 128 * 128 * 2
    tma_service_s_per_load = (
        base_service_s * attention_tile_bytes / base_total_bytes
    )

    rescale_latency_s = args.rescale_latency_ns * 1.0e-9
    rescale_service_s = args.rescale_service_ns * 1.0e-9
    # TileSight requires strictly positive phase/resource durations.  A zero
    # CLI fallback therefore becomes one femtosecond: structurally present,
    # numerically negligible, and still called out as uncalibrated below.
    cast_latency_s = max(args.cast_latency_ns * 1.0e-9, 1.0e-15)
    cast_service_s = max(args.cast_service_ns * 1.0e-9, 1.0e-15)

    kernel = Kernel(
        "tileops_h200_prefill_dual_consumer",
        params={
            "source_kernel": "GQAFwdWsPersistentCausalKernel",
            "tile": (128, 128),
            "half_tile": (64, 128),
            "head_dim": 128,
            "physical_threads": 384,
            "resident_ctas_per_sm": 1,
        },
    )
    with kernel.launch(
        work_grid=(1,),
        physical_grid=(132, 1, 1),
        threads=384,
        residency=1,
        scheduler="persistent",
    ) as launch:
        with launch.periodic("kv", iterations=64, stages=2) as kv:
            k_shared = kv.buffer(
                "K_shared",
                scope="smem",
                shape=(128, 128),
                dtype="fp16",
                slots=2,
                execution_scope="cta",
            )
            v_shared = kv.buffer(
                "V_shared",
                scope="smem",
                shape=(128, 128),
                dtype="fp16",
                slots=2,
                execution_scope="cta",
            )

            with kv.actor("producer", execution_scope="warpgroup") as producer:
                load_k = producer.phase(
                    "load_K",
                    work=Work.copy(
                        attention_tile_bytes,
                        source="gmem",
                        target="smem",
                        tensor="K",
                    ),
                    timing=Timing(
                        latency=tma_service_s_per_load,
                        resources=(
                            ResourceTiming(
                                "tma",
                                service_time=tma_service_s_per_load,
                            ),
                        ),
                    ),
                    writes=(k_shared,),
                )
                load_v = producer.phase(
                    "load_V_previous",
                    work=Work.copy(
                        attention_tile_bytes,
                        source="gmem",
                        target="smem",
                        tensor="V",
                    ),
                    timing=Timing(
                        latency=tma_service_s_per_load,
                        resources=(
                            ResourceTiming(
                                "tma",
                                service_time=tma_service_s_per_load,
                            ),
                        ),
                    ),
                    writes=(v_shared,),
                )
                producer.sequence(load_k.at(0), load_v.at(0), resource="tma")

            phase_by_wg: dict[int, dict[str, Any]] = {}
            for wg in (0, 1):
                with kv.actor(
                    f"consumer_wg{wg}",
                    execution_scope="warpgroup",
                ) as consumer:
                    qk = consumer.phase(
                        f"wg{wg}_qk_ss",
                        work=Work.mma(
                            2 * 64 * 128 * 128,
                            operands="Q_half @ K.T",
                            shape=(64, 128, 128),
                            operand_mode="ss",
                        ),
                        timing=Timing(
                            latency=qk_latency_s,
                            resources=(
                                ResourceTiming(
                                    "tensor",
                                    service_time=tensor_service_s,
                                ),
                            ),
                        ),
                        reads=(k_shared,),
                    )
                    pv = consumer.phase(
                        f"wg{wg}_pv_previous_rs",
                        work=Work.mma(
                            2 * 64 * 128 * 128,
                            operands="P_half @ V",
                            shape=(64, 128, 128),
                            operand_mode="rs",
                        ),
                        timing=Timing(
                            latency=pv_latency_s,
                            resources=(
                                ResourceTiming(
                                    "tensor",
                                    service_time=tensor_service_s,
                                ),
                            ),
                        ),
                        reads=(v_shared,),
                    )
                    softmax = consumer.phase(
                        f"wg{wg}_online_softmax",
                        work=Work.reduce(
                            7 * 64 * 128,
                            operation="tileops_online_max_sum_exp2",
                        ),
                        timing=Timing(
                            latency=softmax_latency_s,
                            resources=(
                                ResourceTiming(
                                    "consumer_compute",
                                    service_time=softmax_service_s,
                                ),
                            ),
                        ),
                    )
                    rescale = consumer.phase(
                        f"wg{wg}_rescale_o",
                        work=Work.pointwise(
                            64 * 128,
                            operation="rescale_accumulator",
                        ),
                        timing=Timing(
                            latency=rescale_latency_s,
                            resources=(
                                ResourceTiming(
                                    "consumer_compute",
                                    service_time=rescale_service_s,
                                ),
                            ),
                        ),
                    )
                    cast = consumer.phase(
                        f"wg{wg}_probability_cast",
                        work=Work.pointwise(
                            64 * 128,
                            operation="fp32_to_fp16_fragment_cast",
                        ),
                        timing=Timing(
                            latency=cast_latency_s,
                            resources=(
                                ResourceTiming(
                                    "consumer_compute",
                                    service_time=cast_service_s,
                                ),
                            ),
                        ),
                    )
                    # These synchronous consumer operations belong to the
                    # same source-code window as QK.  QK/PV themselves are
                    # ordered globally below because named barriers couple
                    # the two actors; keeping them out of this local sequence
                    # avoids duplicating the tensor order constraints.
                    consumer.sequence(
                        softmax.at(0),
                        rescale.at(0),
                        cast.at(0),
                        order="issue",
                    )
                    phase_by_wg[wg] = {
                        "qk": qk,
                        "pv": pv,
                        "softmax": softmax,
                        "rescale": rescale,
                        "cast": cast,
                    }

            # Named barriers 1/2 impose this ping-pong tensor issue order.
            kv.resource_sequence(
                "tensor",
                phase_by_wg[0]["qk"].at(0),
                phase_by_wg[0]["pv"].at(0),
                phase_by_wg[1]["qk"].at(0),
                phase_by_wg[1]["pv"].at(0),
            )

            for wg in (0, 1):
                phases = phase_by_wg[wg]
                kv.after(
                    phases["qk"].done,
                    phases["softmax"].start,
                    name=f"wg{wg}_wait_wgmma_1_qk_ready",
                )
                kv.after(
                    phases["pv"].done,
                    phases["rescale"].start,
                    name=f"wg{wg}_wait_wgmma_0_pv_ready",
                )
                kv.after(
                    phases["softmax"].done,
                    phases["rescale"].start,
                    name=f"wg{wg}_new_scale_ready",
                )
                kv.after(
                    phases["softmax"].done,
                    phases["cast"].start,
                    name=f"wg{wg}_probabilities_ready",
                )
                kv.after(
                    phases["rescale"].done,
                    phases["cast"].start,
                    name=f"wg{wg}_source_rescale_before_cast",
                )
                kv.after(
                    phases["cast"].done,
                    phases["pv"].start,
                    distance=1,
                    name=f"wg{wg}_cast_to_next_pv",
                )
                kv.after(
                    phases["rescale"].done,
                    phases["pv"].start,
                    distance=1,
                    name=f"wg{wg}_rescaled_accumulator_to_next_pv",
                )
                kv.after(
                    phases["cast"].done,
                    phases["qk"].start,
                    distance=1,
                    name=f"wg{wg}_source_loop_cast_complete",
                )
                kv.after(
                    phases["rescale"].done,
                    phases["qk"].start,
                    distance=1,
                    name=f"wg{wg}_source_loop_rescale_complete",
                )
                softmax_state = kv.state(f"wg{wg}_online_softmax_state")
                kv.carry(
                    softmax_state,
                    source=phases["softmax"].done,
                    target=phases["softmax"].start,
                    distance=1,
                )

            kv.pipeline_buffer(
                k_shared,
                acquire=load_k.start,
                release=phase_by_wg[1]["qk"].done,
                capacity=2,
            )
            kv.pipeline_buffer(
                v_shared,
                acquire=load_v.start,
                release=phase_by_wg[1]["pv"].done,
                capacity=2,
            )

    ir = kernel.build()
    dag = ir.lower_periodic("kv")
    try:
        envelope = schedule_periodic_dag(
            dag,
            SearchConfig(
                strategy=args.search_strategy,
                fixed_order_solver="difference",
            ),
        )
    except Exception:
        print(
            json.dumps(
                {
                    "phases": [
                        {
                            "name": phase.name,
                            "iteration_offset": phase.iteration_offset,
                        }
                        for phase in dag.phases
                    ],
                    "dependencies": [
                        {
                            "source": edge.source,
                            "target": edge.target,
                            "distance": edge.iteration_distance,
                            "delay_ns": edge.min_delay * 1.0e9,
                        }
                        for edge in dag.dependencies
                    ],
                    "fixed_resource_orders": [
                        repr(value) for value in dag.fixed_resource_orders
                    ],
                },
                indent=2,
                sort_keys=True,
            )
        )
        raise

    def phase_record(phase: Any) -> dict[str, Any]:
        return {
            "name": phase.name,
            "latency_ns": phase.latency * 1.0e9,
            "iteration_offset": phase.iteration_offset,
            "resources": [
                {
                    "resource": use.resource,
                    "service_ns": use.service_time * 1.0e9,
                    "offset_ns": use.offset * 1.0e9,
                }
                for use in phase.resources
            ],
        }

    return {
        "experiment": "tileops_h200_prefill_dual_consumer_new_api_dag",
        "scope": "one CTA source-code KV-loop window covering both 64-row consumers",
        "physical_execution": {
            "threads_per_cta": 384,
            "producer_warpgroups": 1,
            "consumer_warpgroups": 2,
            "resident_ctas_per_sm": 1,
            "persistent_ctas": 132,
            "registers_per_thread": [24, 240, 240],
        },
        "calibrated_inputs_ns": {
            "qk_ss_latency": qk_latency_s * 1.0e9,
            "pv_rs_latency": pv_latency_s * 1.0e9,
            "wgmma_service_per_half_bundle": tensor_service_s * 1.0e9,
            "softmax_single_wg_latency": softmax_latency_s * 1.0e9,
            "softmax_shared_service_per_op": softmax_service_s * 1.0e9,
            "softmax_dual_wg_advance": float(
                softmax_service_profile["dual_wg_advance_ns_per_iteration"]
            ),
            "tma_service_per_32kib_load": tma_service_s_per_load * 1.0e9,
            "rescale_latency_fallback": args.rescale_latency_ns,
            "cast_latency_fallback": args.cast_latency_ns,
        },
        "calibration_provenance": {
            "qk": str(args.qk_profile),
            "pv": str(args.pv_profile),
            "softmax_latency": str(args.softmax_latency_profile),
            "softmax_service": str(args.softmax_service_profile),
            "tma": str(args.tma_profile),
            "tensor_service": tensor_service_source,
            "qk_pv_softmax_are_locked_h200_cupti": True,
            "rescale_and_cast_are_fallbacks": True,
        },
        "dag": {
            "phases": [phase_record(phase) for phase in dag.phases],
            "dependencies": [
                {
                    "source": edge.source,
                    "target": edge.target,
                    "iteration_distance": edge.iteration_distance,
                    "min_delay_ns": edge.min_delay * 1.0e9,
                }
                for edge in dag.dependencies
            ],
        },
        "lower_bounds_ns": {
            "resource": envelope.lower_bounds.resource_ii * 1.0e9,
            "recurrence": envelope.lower_bounds.recurrence_ii * 1.0e9,
            "credit": envelope.lower_bounds.credit_ii * 1.0e9,
            "overall": envelope.lower_bounds.overall * 1.0e9,
        },
        "schedule": {
            "best_ii_ns": envelope.best.ii * 1.0e9,
            "worst_ii_ns": envelope.worst.ii * 1.0e9,
            "best_phase_starts_ns": {
                name: value * 1.0e9
                for name, value in envelope.best.phase_starts.items()
            },
            "best_resource_orders": _orders(envelope.best),
            "worst_resource_orders": _orders(envelope.worst),
            "search_complete": envelope.search_complete,
            "orderings_explored": envelope.orderings_explored,
            "infeasible_orderings": envelope.infeasible_orderings,
            "unsupported_orderings": envelope.unsupported_orderings,
        },
    }


def main() -> None:
    args = _parse_args()
    _mount_tilesight(args.tilesight_python_path)
    report = _build_and_schedule(args)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
