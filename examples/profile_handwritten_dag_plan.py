"""Run handwritten adapter-owned plans through TileSight's generic new API."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tilesight-python-path", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def _mount_tilesight(path: Path) -> None:
    root = path.resolve()
    if not (root / "tilesight" / "tilesight_new_api").is_dir():
        raise ValueError(f"invalid TileSight source root: {root}")
    sys.path.insert(0, str(root))


def _semantic(kernel_id: str, grid: tuple[int, int, int], threads: int) -> Any:
    from tilesight_for_tilelang.models import (
        CoverageReport,
        KernelPlan,
        LaunchPlan,
        Provenance,
    )

    provenance = Provenance(
        tilelang_version="synthetic-contract",
        tilelang_commit=None,
        target_arch="synthetic",
        checkpoint="handwritten_plan",
        specialization={},
        structural_hash=f"contract:{kernel_id}",
    )
    return KernelPlan(
        schema_version="0.1",
        kernel_id=kernel_id,
        provenance=provenance,
        launch=LaunchPlan(grid=grid, block=(threads, 1, 1)),
        buffers=(),
        loops=(),
        operations=(),
        dependencies=(),
        schedule_attributes={},
        coverage=CoverageReport(
            total_components=0,
            decoded_components=0,
            opaque_components=0,
            unsupported_components=0,
            unknown_op_names=(),
            unconsumed_annotations=(),
            semantic_complete=True,
            dependency_complete=True,
        ),
        diagnostics=(),
    )


def _source(label: str) -> Any:
    from tilesight_for_tilelang.models import FactSource

    return FactSource(
        kind="user_assertion",
        extractor_id="official_contract_fixture",
        checkpoint="handwritten_plan",
        confidence="exact",
        details={"label": label},
    )


def build_nested_bundle() -> tuple[Any, Any]:
    from tilesight_for_tilelang.costs import PhaseCost, ResourceCost, StaticPlanCostOracle
    from tilesight_for_tilelang.models import (
        AnalysisPlanBundle,
        OccupancyEstimate,
        PLAN_BUNDLE_SCHEMA_VERSION,
        PeriodicAxisPlan,
        PeriodicLoopPlan,
        PhaseOccurrencePlan,
        PhaseRegionPlan,
        PhysicalLaunchFacts,
        PipelineBufferPlan,
        EventRefPlan,
        LoopRegionPlan,
        ScheduleActorPlan,
        ScheduleBufferPlan,
        ScheduleCoverageReport,
        SchedulePhasePlan,
        SchedulePlan,
        SequenceRegionPlan,
        WorkPlan,
    )

    load = SchedulePhasePlan(
        "load",
        "producer",
        WorkPlan("load", bytes=128, engine="tma", attributes={"source": "ddr", "destination": "smem"}),
        write_buffer_ids=("tile",),
    )
    mma = SchedulePhasePlan(
        "mma",
        "tensor",
        WorkPlan("compute", flops=4096, engine="tensor", attributes={"op": "mma"}),
        read_buffer_ids=("tile",),
    )
    loop = PeriodicLoopPlan(
        id="inner_pipeline",
        iterations=64,
        stages=2,
        buffers=(ScheduleBufferPlan("tile", "smem", (32,), "fp32", slots=2),),
        actors=(
            ScheduleActorPlan("producer", "producer", "warpgroup", phase_ids=("load",)),
            ScheduleActorPlan("tensor", "consumer", "warpgroup", phase_ids=("mma",)),
        ),
        phases=(load, mma),
        pipeline_buffers=(
            PipelineBufferPlan(
                "tile",
                EventRefPlan("load", "start"),
                EventRefPlan("mma", "done"),
                capacity=2,
            ),
        ),
    )
    standalone = tuple(
        SchedulePhasePlan(name, "serial", WorkPlan("opaque", attributes={"op": name}))
        for name in (
            "inner_prologue",
            "inner_epilogue",
            "kernel_prologue",
            "kernel_epilogue",
        )
    )
    inner = LoopRegionPlan(
        "inner_k",
        trip_count=64,
        prologue=PhaseRegionPlan("inner_prologue_region", "inner_prologue"),
        body=SequenceRegionPlan(
            "load_mma",
            (
                PhaseRegionPlan("load_region", "load"),
                PhaseRegionPlan("mma_region", "mma"),
            ),
        ),
        epilogue=PhaseRegionPlan("inner_epilogue_region", "inner_epilogue"),
        periodic_axis=PeriodicAxisPlan("inner_pipeline", "periodic_best"),
    )
    root = LoopRegionPlan(
        "outer_tiles",
        trip_count=2,
        prologue=PhaseRegionPlan("kernel_prologue_region", "kernel_prologue"),
        body=inner,
        epilogue=PhaseRegionPlan("kernel_epilogue_region", "kernel_epilogue"),
    )
    schedule = SchedulePlan(
        schema_version=PLAN_BUNDLE_SCHEMA_VERSION,
        launch_name="main",
        work_grid=(8,),
        scheduler="static",
        cluster=(1, 1, 1),
        periodic_loops=(loop,),
        root_region=root,
        standalone_phases=standalone,
        coverage=ScheduleCoverageReport(
            total_phases=6,
            decoded_phases=6,
            dependency_complete=True,
            buffer_lifetime_complete=True,
            resource_order_status="unconstrained",
        ),
    )
    source = _source("native_nested")
    bundle = AnalysisPlanBundle(
        schema_version=PLAN_BUNDLE_SCHEMA_VERSION,
        semantic=_semantic("native_nested_plan", (8, 1, 1), 128),
        schedule=schedule,
        physical=PhysicalLaunchFacts(
            physical_grid=(8,),
            physical_block=(128, 1, 1),
            cluster=(1, 1, 1),
            sources=(source,),
        ),
        occupancy=OccupancyEstimate(2, ("user_contract",), {}, source),
    )
    oracle = StaticPlanCostOracle(
        {
            "load": PhaseCost(10e-9, (ResourceCost("tma", 4e-9),)),
            "mma": PhaseCost(6e-9, (ResourceCost("tensor", 6e-9),)),
            "inner_prologue": PhaseCost(2e-9),
            "inner_epilogue": PhaseCost(3e-9),
            "kernel_prologue": PhaseCost(1e-9),
            "kernel_epilogue": PhaseCost(1e-9),
        }
    )
    return bundle, oracle


def build_multi_order_bundle() -> tuple[Any, Any]:
    from tilesight_for_tilelang.costs import PhaseCost, ResourceCost, StaticPlanCostOracle
    from tilesight_for_tilelang.models import (
        AnalysisPlanBundle,
        EventDependencyPlan,
        EventRefPlan,
        OccupancyEstimate,
        PLAN_BUNDLE_SCHEMA_VERSION,
        PeriodicAxisPlan,
        PeriodicLoopPlan,
        PhaseRegionPlan,
        PhysicalLaunchFacts,
        LoopRegionPlan,
        ScheduleActorPlan,
        ScheduleCoverageReport,
        SchedulePhasePlan,
        SchedulePlan,
        SequenceRegionPlan,
        WorkPlan,
    )

    phase_ids = ("a", "b", "c", "d")
    phases = tuple(
        SchedulePhasePlan(name, f"actor_{name}", WorkPlan("opaque", attributes={"op": name}))
        for name in phase_ids
    )
    loop = PeriodicLoopPlan(
        id="multi_order_loop",
        iterations=8,
        stages=None,
        buffers=(),
        actors=tuple(
            ScheduleActorPlan(f"actor_{name}", "generic", phase_ids=(name,))
            for name in phase_ids
        ),
        phases=phases,
        dependencies=(
            EventDependencyPlan(
                EventRefPlan("c", "done"),
                EventRefPlan("d", "start"),
                iteration_distance=1,
                reason="cross_iteration",
            ),
        ),
    )
    root = LoopRegionPlan(
        "multi_order_region",
        trip_count=8,
        body=SequenceRegionPlan(
            "source_body",
            tuple(PhaseRegionPlan(f"{name}_region", name) for name in phase_ids),
        ),
        periodic_axis=PeriodicAxisPlan("multi_order_loop", "periodic_best"),
    )
    schedule = SchedulePlan(
        schema_version=PLAN_BUNDLE_SCHEMA_VERSION,
        launch_name="main",
        work_grid=(1,),
        scheduler="static",
        cluster=(1, 1, 1),
        periodic_loops=(loop,),
        root_region=root,
        coverage=ScheduleCoverageReport(
            total_phases=4,
            decoded_phases=4,
            dependency_complete=True,
            buffer_lifetime_complete=True,
            resource_order_status="unconstrained",
        ),
    )
    source = _source("multi_order")
    bundle = AnalysisPlanBundle(
        schema_version=PLAN_BUNDLE_SCHEMA_VERSION,
        semantic=_semantic("multi_order_plan", (1, 1, 1), 128),
        schedule=schedule,
        physical=PhysicalLaunchFacts(
            physical_grid=(1,),
            physical_block=(128, 1, 1),
            cluster=(1, 1, 1),
            sources=(source,),
        ),
        occupancy=OccupancyEstimate(1, ("user_contract",), {}, source),
    )
    oracle = StaticPlanCostOracle(
        {
            "a": PhaseCost(
                3.0,
                (ResourceCost("r0", 1.0), ResourceCost("r1", 1.0)),
            ),
            "b": PhaseCost(3.0, (ResourceCost("r1", 1.0),)),
            "c": PhaseCost(3.0, (ResourceCost("r0", 1.0),)),
            # The backend-only official test uses latency=1/service=2.  The
            # typed frontend correctly requires each reservation to end by
            # phase completion.  No edge consumes d.done, so raising its
            # completion latency to 2 preserves the official II envelope.
            "d": PhaseCost(2.0, (ResourceCost("r1", 2.0),)),
        }
    )
    return bundle, oracle


def main() -> None:
    args = _parse_args()
    _mount_tilesight(args.tilesight_python_path)

    from tilesight.fused_op_pipeline_wave.periodic_schedule import (
        SearchConfig,
        evaluate_resource_ordering,
        schedule_periodic_dag,
    )
    from tilesight.tilesight_new_api import NativeModelOptions
    from tilesight_for_tilelang.plan_validation import validate_analysis_plan
    from tilesight_for_tilelang.tilesight_new_api_bridge import (
        lower_analysis_plan,
        lower_periodic_dags,
        model_analysis_plan_native,
    )

    nested_bundle, nested_oracle = build_nested_bundle()
    nested_validation = validate_analysis_plan(nested_bundle)
    if not nested_validation.valid:
        raise AssertionError(nested_validation.diagnostics)
    _nested_program, nested_result = model_analysis_plan_native(
        nested_bundle,
        arch=SimpleNamespace(
            sm_count=2,
            configurable_smem_capacity=128 * 1024,
            tmem_capacity_per_sm=0,
        ),
        cost_oracle=nested_oracle,
        options=NativeModelOptions(
            ii_mode="periodic_best",
            multi_cta_policy="resource_bound",
            kernel_launch_s=2e-6,
        ),
    )

    multi_bundle, multi_oracle = build_multi_order_bundle()
    multi_validation = validate_analysis_plan(multi_bundle)
    if not multi_validation.valid:
        raise AssertionError(multi_validation.diagnostics)
    multi_program = lower_analysis_plan(multi_bundle, multi_oracle)
    dag = lower_periodic_dags(multi_program)["multi_order_loop"]
    envelope = schedule_periodic_dag(dag, SearchConfig(strategy="exact"))
    best_fixed = evaluate_resource_ordering(dag, envelope.best.resource_orders)
    worst_fixed = evaluate_resource_ordering(dag, envelope.worst.resource_orders)

    report = {
        "experiment": "handwritten_analysis_plan_to_tilesight_new_api",
        "nested": {
            "validation": "complete",
            "selected_ii_ns": next(
                child.selected_ii_s * 1e9
                for child in nested_result.region.children
                if child.name == "inner_k"
            ),
            "waves": nested_result.grid.waves,
            "kernel_body_us": nested_result.kernel_body_s * 1e6,
            "total_us": nested_result.total_s * 1e6,
            "residency_source": dict(nested_result.provenance)["residency_source"],
        },
        "multi_order": {
            "validation": "complete",
            "resource_ii": envelope.lower_bounds.resource_ii,
            "best_ii": envelope.best.ii,
            "worst_ii": envelope.worst.ii,
            "best_orders": {
                key: list(value) for key, value in envelope.best.resource_orders.items()
            },
            "worst_orders": {
                key: list(value) for key, value in envelope.worst.resource_orders.items()
            },
            "best_fixed_replay_ii": best_fixed.ii,
            "worst_fixed_replay_ii": worst_fixed.ii,
            "search_complete": envelope.search_complete,
        },
    }
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + os.linesep, encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
