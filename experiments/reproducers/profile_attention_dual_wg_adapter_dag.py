"""Run an audited dual-consumer Attention graph through the adapter backend.

The graph is expressed only as primitive phases, dependencies, actor domains,
buffers and resource orders.  No Attention-family classifier or specialized
TileSight FA frontend is used.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path, required=True)
    parser.add_argument("--calibration-dir", type=Path, required=True)
    parser.add_argument("--gemm-model-report", type=Path, required=True)
    parser.add_argument("--tma-profile", type=Path, required=True)
    parser.add_argument("--grid-breakdown", type=Path)
    parser.add_argument("--cupti-comparison", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _semantic():
    from tilesight_for_tilelang.models import (
        CoverageReport,
        KernelPlan,
        LaunchPlan,
        Provenance,
    )

    return KernelPlan(
        "0.1",
        "tileops_dual_wg_attention_primitive_graph",
        Provenance(
            "0.1.12",
            None,
            "sm_90a",
            "audited_graph_fixture",
            {},
            "contract:tileops-dual-wg-attention",
        ),
        LaunchPlan((132, 1, 1), (384, 1, 1)),
        (),
        (),
        (),
        (),
        {},
        CoverageReport(0, 0, 0, 0, (), (), True, True),
        (),
    )


def build_bundle_and_oracle(
    calibration_dir: Path,
    gemm_model_report: Path,
    tma_profile_path: Path,
):
    from tilesight_for_tilelang.costs import (
        PhaseCost,
        ResourceCost,
        StaticPlanCostOracle,
    )
    from tilesight_for_tilelang.models import (
        ActorDomainPlan,
        AnalysisPlanBundle,
        EventDependencyPlan,
        EventRefPlan,
        FactSource,
        LoopRegionPlan,
        OccupancyEstimate,
        PLAN_BUNDLE_SCHEMA_VERSION,
        PeriodicAxisPlan,
        PeriodicLoopPlan,
        PhaseOccurrencePlan,
        PhasePhysicalBinding,
        PhaseRegionPlan,
        PhysicalInstructionGroupPlan,
        PhysicalLaunchFacts,
        PhysicalThreadGroupPlan,
        PipelineBufferPlan,
        ResourceOrderPlan,
        ScheduleActorPlan,
        ScheduleBufferPlan,
        ScheduleCoverageReport,
        SchedulePhasePlan,
        SchedulePlan,
        ScheduleStatePlan,
        SequenceRegionPlan,
        SourceReferencePlan,
        StateCarryPlan,
        WorkPlan,
    )

    qk_profile = _load(calibration_dir / "qk-ss-profile.json")["profile"]
    pv_profile = _load(calibration_dir / "pv-rs-profile.json")["profile"]
    softmax_latency = _load(
        calibration_dir / "softmax-chain-wgmma-layout-profile.json"
    )
    softmax_service = _load(calibration_dir / "dual-wg-softmax-chain-profile.json")
    tma_profile = _load(tma_profile_path)
    gemm_reference = _load(gemm_model_report)

    qk_latency = float(qk_profile["dependent_latency_s_per_iteration"])
    pv_latency = float(pv_profile["dependent_latency_s_per_iteration"])
    softmax_latency_s = float(softmax_latency["dependent_latency_s_per_iteration"])
    softmax_service_s = float(softmax_service["aggregate_service_ns_per_softmax_op"]) * 1e-9
    tensor_service = (
        float(gemm_reference["model"]["per_iteration_service_ns"]["tensor"])
        / int(
            gemm_reference["wgmma_workload_calibration"]["key"][
                "instructions_per_iteration"
            ]
        )
        * 8
        * 1e-9
    )
    tma_base = tma_profile["profiles"]["mixed"]["profile"]
    tma_service = (
        float(tma_base["steady_service_s_per_iteration"])
        * (128 * 128 * 2)
        / (
            int(tma_base["key"]["bytes_per_request"])
            * int(tma_base["key"]["requests_per_iteration"])
        )
    )
    rescale = 25.716e-9
    cast = 1e-15

    phase_specs = (
        ("load_K", "producer", WorkPlan("load", bytes=32768, engine="tma"), (), ("K_shared",)),
        ("load_V_previous", "producer", WorkPlan("load", bytes=32768, engine="tma"), (), ("V_shared",)),
        ("wg0_qk_ss", "consumer_wg0", WorkPlan("compute", flops=2 * 64 * 128 * 128, engine="tensor", attributes={"operand_mode": "ss"}), ("K_shared",), ()),
        ("wg0_pv_previous_rs", "consumer_wg0", WorkPlan("compute", flops=2 * 64 * 128 * 128, engine="tensor", attributes={"operand_mode": "rs"}), ("V_shared",), ()),
        ("wg0_online_softmax", "consumer_wg0", WorkPlan("reduce", flops=7 * 64 * 128, engine="sfu"), (), ()),
        ("wg0_rescale_o", "consumer_wg0", WorkPlan("compute", flops=64 * 128, engine="cuda"), (), ()),
        ("wg0_probability_cast", "consumer_wg0", WorkPlan("compute", flops=64 * 128, engine="cuda"), (), ()),
        ("wg1_qk_ss", "consumer_wg1", WorkPlan("compute", flops=2 * 64 * 128 * 128, engine="tensor", attributes={"operand_mode": "ss"}), ("K_shared",), ()),
        ("wg1_pv_previous_rs", "consumer_wg1", WorkPlan("compute", flops=2 * 64 * 128 * 128, engine="tensor", attributes={"operand_mode": "rs"}), ("V_shared",), ()),
        ("wg1_online_softmax", "consumer_wg1", WorkPlan("reduce", flops=7 * 64 * 128, engine="sfu"), (), ()),
        ("wg1_rescale_o", "consumer_wg1", WorkPlan("compute", flops=64 * 128, engine="cuda"), (), ()),
        ("wg1_probability_cast", "consumer_wg1", WorkPlan("compute", flops=64 * 128, engine="cuda"), (), ()),
    )
    phases = tuple(
        SchedulePhasePlan(name, actor, work, reads, writes)
        for name, actor, work, reads, writes in phase_specs
    )
    actors = (
        ScheduleActorPlan(
            "producer",
            "producer",
            "warpgroup",
            phase_ids=("load_K", "load_V_previous"),
            sequence=(PhaseOccurrencePlan("load_K"), PhaseOccurrencePlan("load_V_previous")),
        ),
        *tuple(
            ScheduleActorPlan(
                f"consumer_wg{wg}",
                "consumer",
                "warpgroup",
                phase_ids=tuple(
                    name for name, actor, *_rest in phase_specs if actor == f"consumer_wg{wg}"
                ),
                sequence=tuple(
                    PhaseOccurrencePlan(f"wg{wg}_{suffix}")
                    for suffix in ("online_softmax", "rescale_o", "probability_cast")
                ),
            )
            for wg in (0, 1)
        ),
    )

    dependencies = []
    for wg in (0, 1):
        qk = f"wg{wg}_qk_ss"
        pv = f"wg{wg}_pv_previous_rs"
        soft = f"wg{wg}_online_softmax"
        scale = f"wg{wg}_rescale_o"
        cast_id = f"wg{wg}_probability_cast"
        dependencies.extend(
            (
                EventDependencyPlan(EventRefPlan(qk, "done"), EventRefPlan(soft, "start"), reason="qk_ready"),
                EventDependencyPlan(EventRefPlan(pv, "done"), EventRefPlan(scale, "start"), reason="pv_ready"),
                EventDependencyPlan(EventRefPlan(soft, "done"), EventRefPlan(scale, "start"), reason="scale_ready"),
                EventDependencyPlan(EventRefPlan(soft, "done"), EventRefPlan(cast_id, "start"), reason="probabilities_ready"),
                EventDependencyPlan(EventRefPlan(scale, "done"), EventRefPlan(cast_id, "start"), reason="rescale_before_cast"),
                EventDependencyPlan(EventRefPlan(cast_id, "done"), EventRefPlan(pv, "start"), 1, reason="cast_to_next_pv"),
                EventDependencyPlan(EventRefPlan(scale, "done"), EventRefPlan(pv, "start"), 1, reason="accumulator_to_next_pv"),
                EventDependencyPlan(EventRefPlan(cast_id, "done"), EventRefPlan(qk, "start"), 1, reason="cast_to_next_qk"),
                EventDependencyPlan(EventRefPlan(scale, "done"), EventRefPlan(qk, "start"), 1, reason="rescale_to_next_qk"),
            )
        )
    source = FactSource(
        "user_assertion",
        "tileops_h200_prefill_physical_audit",
        "generated_cuda_and_sass",
        "exact",
    )
    loop = PeriodicLoopPlan(
        "kv",
        64,
        2,
        (
            ScheduleBufferPlan("K_shared", "smem", (128, 128), "fp16", 2),
            ScheduleBufferPlan("V_shared", "smem", (128, 128), "fp16", 2),
        ),
        actors,
        phases,
        dependencies=tuple(dependencies),
        states=(ScheduleStatePlan("wg0_softmax_state"), ScheduleStatePlan("wg1_softmax_state")),
        carries=tuple(
            StateCarryPlan(
                f"wg{wg}_softmax_state",
                EventRefPlan(f"wg{wg}_online_softmax", "done"),
                EventRefPlan(f"wg{wg}_online_softmax", "start"),
                1,
            )
            for wg in (0, 1)
        ),
        pipeline_buffers=(
            PipelineBufferPlan("K_shared", EventRefPlan("load_K", "start"), EventRefPlan("wg1_qk_ss", "done"), 2),
            PipelineBufferPlan("V_shared", EventRefPlan("load_V_previous", "start"), EventRefPlan("wg1_pv_previous_rs", "done"), 2),
        ),
        fixed_resource_orders=(
            ResourceOrderPlan("tma", (PhaseOccurrencePlan("load_K"), PhaseOccurrencePlan("load_V_previous")), source),
            ResourceOrderPlan(
                "tensor",
                tuple(
                    PhaseOccurrencePlan(name)
                    for name in (
                        "wg0_qk_ss",
                        "wg0_pv_previous_rs",
                        "wg1_qk_ss",
                        "wg1_pv_previous_rs",
                    )
                ),
                source,
            ),
        ),
    )
    root = LoopRegionPlan(
        "kv_region",
        64,
        SequenceRegionPlan(
            "kv_source_body",
            tuple(PhaseRegionPlan(f"{phase.id}_region", phase.id) for phase in phases),
        ),
        periodic_axis=PeriodicAxisPlan("kv", "periodic_best"),
    )
    schedule = SchedulePlan(
        PLAN_BUNDLE_SCHEMA_VERSION,
        "main",
        (132,),
        "persistent",
        (1, 1, 1),
        (loop,),
        root,
        coverage=ScheduleCoverageReport(12, 12, True, True, "fixed"),
    )
    thread_groups = (
        PhysicalThreadGroupPlan("producer", 128, 4, 24, "setmaxnreg", source, "wg:producer"),
        PhysicalThreadGroupPlan("consumer", 128, 4, 240, "setmaxnreg", source, "wg:consumer0"),
        PhysicalThreadGroupPlan("consumer", 128, 4, 240, "setmaxnreg", source, "wg:consumer1"),
    )
    instruction_groups = (
        PhysicalInstructionGroupPlan("wgmma", "shared_shared", (64, 128, 16), ("float16", "float16"), "float32", 0, 2, source, "wgmma:qk:ss"),
        PhysicalInstructionGroupPlan("wgmma", "register_shared", (64, 128, 16), ("float16", "float16"), "float32", 0, 2, source, "wgmma:pv:rs"),
    )
    evidence = (SourceReferencePlan("user_assertion", symbol="GQAFwdWsPersistentCausalKernel"),)
    bindings = []
    for wg in (0, 1):
        domain = ActorDomainPlan("warpgroup", 1, ("consumer",), "producer_consumer_split")
        bindings.extend(
            (
                PhasePhysicalBinding(f"wg{wg}_qk_ss", (f"wg:consumer{wg}", "wgmma:qk:ss"), domain, evidence),
                PhasePhysicalBinding(f"wg{wg}_pv_previous_rs", (f"wg:consumer{wg}", "wgmma:pv:rs"), domain, evidence),
            )
        )
    producer_domain = ActorDomainPlan("warpgroup", 1, ("producer",), "producer_consumer_split")
    bindings.extend(
        PhasePhysicalBinding(name, ("wg:producer",), producer_domain, evidence)
        for name in ("load_K", "load_V_previous")
    )
    bundle = AnalysisPlanBundle(
        PLAN_BUNDLE_SCHEMA_VERSION,
        _semantic(),
        schedule,
        PhysicalLaunchFacts(
            (132, 1, 1),
            (384, 1, 1),
            thread_groups,
            instruction_groups,
            dynamic_smem_bytes=98304,
            cluster=(1, 1, 1),
            sources=(source,),
        ),
        OccupancyEstimate(1, ("registers",), {"registers": 1}, source),
        phase_bindings=tuple(bindings),
    )
    costs = {
        "load_K": PhaseCost(tma_service, (ResourceCost("tma", tma_service),), "exact_workload", "locked H200 TMA CUPTI"),
        "load_V_previous": PhaseCost(tma_service, (ResourceCost("tma", tma_service),), "exact_workload", "locked H200 TMA CUPTI"),
    }
    for wg in (0, 1):
        costs.update(
            {
                f"wg{wg}_qk_ss": PhaseCost(qk_latency, (ResourceCost("tensor", tensor_service),), "exact_workload", "locked H200 QK CUPTI"),
                f"wg{wg}_pv_previous_rs": PhaseCost(pv_latency, (ResourceCost("tensor", tensor_service),), "exact_workload", "locked H200 PV CUPTI"),
                f"wg{wg}_online_softmax": PhaseCost(softmax_latency_s, (ResourceCost("consumer_compute", softmax_service_s),), "exact_workload", "locked H200 softmax CUPTI"),
                f"wg{wg}_rescale_o": PhaseCost(rescale, (ResourceCost("consumer_compute", rescale),), "synthetic_contract", "explicit fallback"),
                f"wg{wg}_probability_cast": PhaseCost(cast, (ResourceCost("consumer_compute", cast),), "synthetic_contract", "negligible explicit fallback"),
            }
        )
    return bundle, StaticPlanCostOracle(costs)


def main() -> None:
    args = _args()
    sys.path.insert(0, str(args.tilesight_python_path.resolve()))
    from tilesight.tilesight_new_api import NativeModelOptions
    from tilesight_for_tilelang.model_backends import default_model_backend_registry
    from tilesight_for_tilelang.outcome import profile_analysis_bundle

    bundle, oracle = build_bundle_and_oracle(
        args.calibration_dir,
        args.gemm_model_report,
        args.tma_profile,
    )
    backends = default_model_backend_registry()
    _program, outcome = profile_analysis_bundle(
        bundle,
        arch=SimpleNamespace(
            sm_count=132,
            configurable_smem_capacity=228 * 1024,
            tmem_capacity_per_sm=0,
        ),
        cost_oracle=oracle,
        native_options=NativeModelOptions(
            launch_name="main",
            resident_ctas_per_sm=1,
            kernel_launch_s=0.0,
        ),
        backend_registry=backends,
    )
    envelope = outcome.order_envelopes[0]
    output = {
        "experiment": "adapter_generic_dag_dual_wg_attention",
        "facts_digest": bundle.facts_digest,
        "backend_id": "tilesight",
        "backend_registry_digest": backends.snapshot_digest,
        "phase_count": len(bundle.schedule.periodic_loops[0].phases),
        "attention_family_classifier_used": False,
        "best_ii_ns": envelope.optimistic.ii_s * 1e9,
        "worst_ii_ns": envelope.pessimistic.ii_s * 1e9,
        "resource_lower_bound_ns": envelope.resource_lower_bound_s * 1e9,
        "orderings_explored": envelope.orderings_explored,
        "search_complete": envelope.search_complete,
        "outcome_status": outcome.status,
    }
    if args.grid_breakdown is not None and args.cupti_comparison is not None:
        grid = _load(args.grid_breakdown)
        cupti = _load(args.cupti_comparison)
        actual = {
            int(item["sequence"]): float(item["cupti_kernel_body_us"])
            for item in cupti["points"]
        }
        points = []
        for item in grid["points"]:
            sequence = int(item["sequence"])
            steady = int(item["critical_kv_iterations"]) - int(item["critical_tiles"])
            boundary = float(item["prologue_us"]) + float(item["epilogue_us"])
            best = boundary + steady * output["best_ii_ns"] * 1e-3
            worst = boundary + steady * output["worst_ii_ns"] * 1e-3
            points.append(
                {
                    "sequence": sequence,
                    "cupti_kernel_body_us": actual[sequence],
                    "adapter_best_us": best,
                    "adapter_worst_us": worst,
                    "cupti_within_adapter_envelope": best <= actual[sequence] <= worst,
                }
            )
        output["cupti_points"] = points
    rendered = json.dumps(output, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
